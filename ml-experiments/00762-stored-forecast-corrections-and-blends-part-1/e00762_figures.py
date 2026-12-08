"""Experiment 762: the figures and the plain-terms table of the write-up (CPU).

The grid supply points are substations, so the charts name the series and carry calendar dates. The
Primaries are substations too. Colours come from `plotting.ocf_theme`.

The example forecasts (figures 5) recompute the corrected forecasts of the development months by
running the states of `e00762_gsp_run` (`RState`, `BlendState`) for the full 10-seed arm R again,
month after month, with no seed deleted. The recomputed weights are checked against the stored fits
in `scores_dev/fits`, and the check is printed. The recomputed forecasts of every scored origin are
cached (the 5, 50, and 95% quantiles) in `scores_dev/figure_examples.npz`; pass `--refresh` to
recompute them.

Writes SVGs to `docs/ml-experiments/00762-.../` and, to `scores_dev/`, `plain_terms.csv`.

Usage: `run_e762.sh e00762_figures.py [--refresh] [--skip-primary]`.
"""

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import altair as alt
import e00761_core as base  # ty: ignore[import-not-found]
import e00761_run as run761  # ty: ignore[import-not-found]
import e00762_core as core
import e00762_gsp_report as report
import e00762_gsp_run as run
import numpy as np
import polars as pl
from plotting import ocf_theme
from studies.charts import wrapped

DOCS_DIR: Final[Path] = Path(__file__).resolve().parents[2] / "docs" / "ml-experiments" / run.NAME
DEV_DIR: Final[Path] = run.DATA_DIR / "scores_dev"
SEALED_DIR: Final[Path] = run.DATA_DIR / "scores_sealed"
PRIMARY_DIR: Final[Path] = run.DATA_DIR / "primary"
CACHE_PATH: Final[Path] = DEV_DIR / "figure_examples.npz"
PLAIN_TERMS_PATH: Final[Path] = DEV_DIR / "plain_terms.csv"
Panel = alt.LayerChart | alt.FacetChart
"""A layered panel of a stacked figure, as Altair types the result of `.properties`."""
WIDTH: Final[int] = 680
PLOT_WIDTH: Final[int] = 540
TEXT_CHARACTERS: Final[int] = 105
MAX_SVG_BYTES: Final[int] = 500_000
LABEL: Final[dict[int, str]] = {28: "Series 28 (Bicker Fen 132kV)", 27: "Series 27 (Walpole 132kV)"}
SERIES_COLOUR: Final[dict[int, str]] = {28: ocf_theme.DATA_BLUE, 27: ocf_theme.BRAND_ORANGE}
ARM_COLOUR: Final[dict[str, str]] = {
    "A1": ocf_theme.BRAND_ORANGE,
    "B1": ocf_theme.DATA_BLUE,
    "D1": ocf_theme.DATA_PURPLE,
}
ARM_NAME: Final[dict[str, str]] = {
    "A1": "A1, shifted by the last 3 days' error (test 1)",
    "B1": "B1, blended with the stitched MSA (test 2)",
    "D1": "D1, blended with the previous day's forecast (test 4)",
}
REFERENCE_COLOUR: Final[str] = "#7A7A7A"
READING_COLOUR: Final[str] = "#222222"
BAND_LABELS: Final[dict[str, str]] = {
    "d0_1": "0 to 1 days",
    "d1_3": "1 to 3 days",
    "d3_7": "3 to 7 days",
    "d7_14": "7 to 14 days",
}
TEST_OF_PAIR: Final[dict[str, str]] = {
    "A1-R": "1",
    "A3-R": "1 (staleness readout)",
    "B1-better": "2",
    "B1-R_c": "2",
    "M1st-R_c": "2",
    "better-R_c": "2",
    "D1-R": "4",
    "M1st_D1-M1st": "4 (on M1-st)",
    "FLOOR_a-FLOOR_a_better": "4 (noise floor)",
    "FLOOR_c-FLOOR_c_better": "2 (noise floor)",
}
FIGURE_PANELS: Final[tuple[tuple[str, str, str], ...]] = (
    ("A1-R", "Test 1: A1 (recent-error shift) minus arm R", "A1"),
    ("B1-better", "Test 2: blend of arm R and MSA minus the better earlier member", "B1"),
    ("D1-R", "Test 4: blend with the previous day's forecast minus arm R", "D1"),
)
DEV_MONTH_LABELS: Final[tuple[str, ...]] = run.DEV_SCORED
QUANTILE_COLUMNS: Final[tuple[int, int, int]] = (base.Q05, core.Q50, base.Q95)
EXAMPLE_ARMS: Final[tuple[str, ...]] = ("R", "A1", "B1", "D1")
DAY_AHEAD_STEPS: Final[int] = 96
"""Half-hours of the day-ahead panel: 48 hours, so the 12:00 UTC seam 24 hours in is visible."""
MIN_EXAMPLE_COVERAGE: Final[float] = 0.8
"""The least share of the day-ahead and 14-day readings an example origin must have."""
FIXED_EXAMPLES: Final[dict[str, str]] = {"winter": "2026-01-14", "summer": "2026-06-10"}
PRIMARY_REFITS: Final[tuple[str, ...]] = ("2026-02", "2026-04", "2026-06")
PRIMARY_RESAMPLES: Final[int] = 5_000
PRIMARY_LEVEL: Final[float] = 95.0
PRIMARY_BAND_DAYS: Final[tuple[tuple[str, float, float], ...]] = (
    ("d0_1", 0.0, 1.0),
    ("d1_3", 1.0, 3.0),
    ("d3_7", 3.0, 7.0),
    ("d7_14", 7.0, 14.0),
)
PRIMARY_AXIS_FLOOR: Final[float] = -1.5
"""Interval ends below this are drawn at it, so a wide interval does not squeeze the others."""
PRIMARY_STRATA: Final[tuple[str, ...]] = ("cold_forecast", "cold_outcome", "all")
GROUP_COLOUR: Final[dict[str, str]] = {
    "six": ocf_theme.DATA_BLUE,
    "eight": ocf_theme.BRAND_ORANGE,
}
GROUP_LABEL: Final[dict[str, str]] = {
    "six": "6 signed-MW Primaries",
    "eight": "8 MVA-only Primaries",
}


# ------------------------------------------------------------------------------ chart plumbing


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write a chart as SVG, optimise it with svgo, and check its size."""
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    path = DOCS_DIR / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "--yes", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
        capture_output=True,
    )
    size = path.stat().st_size
    if size > MAX_SVG_BYTES:
        msg = f"{path} is {size:,} bytes, over 500 KB"
        raise ValueError(msg)
    print(f"wrote {path.name} ({size / 1000:.0f} KB)", flush=True)


def titled(*, chart: alt.TopLevelMixin, title: str, subtitle: str) -> alt.TopLevelMixin:
    """Give a chart a title and a subtitle, each wrapped to the plot's width."""
    return chart.properties(
        title=alt.TitleParams(
            text=wrapped(text=title, width=TEXT_CHARACTERS - 20),
            subtitle=wrapped(text=subtitle, width=TEXT_CHARACTERS),
            anchor="start",
            fontSize=14,
            subtitleFontSize=11,
            offset=8,
        )
    )


def panel_title(*, text: str) -> alt.TitleParams:
    """Return the title of one panel of a stacked figure."""
    return alt.TitleParams(text=text, anchor="start", fontSize=12, offset=6)


def row_label_expression(*, labels: list[str]) -> str:
    """Return a Vega expression that names the integer rows of a numeric y axis."""
    expression = "''"
    for i, label in reversed(list(enumerate(labels))):
        expression = f"datum.value == {i} ? '{label}' : {expression}"
    return expression


def padded_domain(*, low: float, high: float, include_zero: bool = True) -> list[float]:
    """Return an x domain around the data, rounded out a little, holding 0 if asked."""
    if include_zero:
        low, high = min(low, 0.0), max(high, 0.0)
    pad = 0.08 * max(high - low, 1e-6)
    return [float(low - pad), float(high + pad)]


# ------------------------------------------------------------------------------ plain terms


def sealed_contrasts() -> pl.DataFrame | None:
    """Return the sealed block's contrasts (arm R only), or None if the block was not run."""
    if not (SEALED_DIR / "jack").exists():
        return None
    jack = report.read_table(block="sealed", name="jack")
    records = []
    for pair in sorted(jack["pair"].unique().to_list()):
        for series in run.SERIES:
            for window in ("all", *core.BAND_NAMES):
                result = report.contrast(jack=jack, pair=pair, window=window, series=series)
                if "lower" in result:
                    records.append(
                        {
                            "pair": pair,
                            "series": series,
                            "window": window,
                            "sealed_point": result["point"],
                            "sealed_rows": result["rows"],
                            "sealed_months_negative": result["months_negative"],
                            "sealed_n_blocks": result["n_blocks"],
                        }
                    )
    return pl.DataFrame(records)


def gsp_plain_terms() -> pl.DataFrame:
    """Return every GSP contrast per series and lead band, with the sealed point beside it."""
    jack = report.read_table(block="dev", name="jack")
    table = report.plain_terms(jack=jack).with_columns(
        test=pl.col("pair").replace_strict(TEST_OF_PAIR, default="other"),
        stratum=pl.lit("all rows"),
        group=pl.col("series").cast(pl.String),
        interval=pl.lit("98.75% (z = 2.498): month-block bootstrap plus seed jackknife"),
    )
    sealed = sealed_contrasts()
    if sealed is not None:
        table = table.join(sealed, on=["pair", "series", "window"], how="left")
    return table


def primary_plain_terms(*, resamples: int = PRIMARY_RESAMPLES) -> pl.DataFrame:
    """Return the Primary pilot's CRPS change by lead band, group, and stratum (uncounted).

    The change is the variant (T1 or T2) minus P0 over the development refits, pooled; the interval
    resamples the 7-day origin blocks of each refit, as `e00762_primary_run` does, at 95%.
    """
    import e00762_primary_calib as calib
    import e00762_primary_inputs as inputs
    import e00762_primary_run as prim

    records = []
    packs = {r: inputs.load_pack(refit=r) for r in PRIMARY_REFITS}
    scores = {
        r: pl.read_parquet(inputs.REPORT_DIR / f"rows_development_{r}.parquet")
        for r in PRIMARY_REFITS
    }
    for variant in ("T1", "T2"):
        for group, group_name in enumerate(prim.GROUP_NAMES):
            for stratum in PRIMARY_STRATA:
                for band, low, high in PRIMARY_BAND_DAYS:
                    sums, counts = [], []
                    for r in PRIMARY_REFITS:
                        pack, rows = packs[r], scores[r]
                        if rows.height != len(pack.y):
                            msg = f"{r}: the per-row scores and the pack differ in length"
                            raise ValueError(msg)
                        delta = (rows[f"crps_{variant.lower()}"] - rows["crps_p0"]).to_numpy()
                        mask = (
                            prim.strata_masks(pack=pack)[stratum]
                            & (pack.group == group)
                            & (pack.lead_days >= low)
                            & (pack.lead_days < high)
                        )
                        s, c = calib.block_sums(
                            values=delta,
                            mask=mask,
                            block=pack.block,
                            n_blocks=int(pack.block.max()) + 1,
                        )
                        sums.append(s)
                        counts.append(c)
                    point, lower, upper = calib.block_interval(
                        sums=sums,
                        counts=counts,
                        level=PRIMARY_LEVEL,
                        resamples=resamples,
                        seed=prim.BOOTSTRAP_SEED,
                    )
                    records.append(
                        {
                            "pair": f"{variant}-P0",
                            "series": None,
                            "window": band,
                            "rows": int(sum(c.sum() for c in counts)),
                            "point": point,
                            "lower": lower,
                            "upper": upper,
                            "months_negative": None,
                            "n_blocks": int(sum(len(c) for c in counts)),
                            "test": "3 (pilot, not counted)",
                            "stratum": stratum,
                            "group": group_name,
                            "interval": f"{PRIMARY_LEVEL:.0f}%: 7-day origin-block bootstrap",
                        }
                    )
    return pl.DataFrame(records, infer_schema_length=None)


def print_plain_terms(*, table: pl.DataFrame) -> None:
    """Print the plain-terms table, one block per test."""
    with pl.Config(
        tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, float_precision=3, fmt_str_lengths=40
    ):
        for test in table["test"].unique(maintain_order=True).to_list():
            print(
                f"\n=== Test {test}: CRPS change, points of effective capacity (negative is better)"
            )
            print(
                table.filter(pl.col("test") == test)
                .select(
                    "pair", "group", "stratum", "window", "rows", "point", "lower", "upper",
                    *[c for c in ("sealed_point",) if c in table.columns],
                    "months_negative",
                )
                .sort("pair", "group", "stratum", "window")
            )  # fmt: skip


# ------------------------------------------------------------------------------ figure 1


def interval_panel(
    *, frame: pl.DataFrame, title: str, show_legend: bool, height: int = 190
) -> Panel:
    """Return one panel: the CRPS change per lead band, two series, with the sealed diamond.

    Args:
        frame: One row per series and band: `band_i`, `series`, `point`, `lower`, `upper`, and
            `sealed_point` (null where the sealed block has no readout).
        title: The panel's title.
        show_legend: Whether the panel draws the series key.
        height: The panel height in pixels.

    Returns:
        The panel.
    """
    labels = [BAND_LABELS[b] for b in core.BAND_NAMES]
    domain = padded_domain(
        low=float(frame["lower"].to_numpy().min()),
        high=float(frame["upper"].to_numpy().max()),
    )
    y_scale = alt.Scale(domain=[len(labels) - 0.5, -0.5])
    y_axis = alt.Axis(
        values=list(range(len(labels))),
        labelExpr=row_label_expression(labels=labels),
        title=None,
        grid=False,
        ticks=False,
        domain=False,
    )
    x_scale = alt.Scale(domain=domain, nice=False)
    stripes = pl.DataFrame({"low": [0.5, 2.5], "high": [1.5, 3.5]})
    stripe_layer = (
        alt.Chart(stripes)
        .mark_rect(color="#EDEDED")
        .encode(  # ty: ignore[missing-attribute]
            y=alt.Y("low:Q", scale=y_scale, axis=y_axis),
            y2="high:Q",
            x=alt.value(0),
            x2=alt.value(PLOT_WIDTH),
        )  # ty: ignore[missing-attribute]
    )
    lane = frame.with_columns(
        lane_y=pl.col("band_i") + pl.when(pl.col("series") == 28).then(-0.17).otherwise(0.17),
        series_name=pl.col("series").replace_strict({28: "Series 28", 27: "Series 27"}),
    )
    colour = alt.Color(
        "series_name:N",
        scale=alt.Scale(
            domain=["Series 28", "Series 27"],
            range=[SERIES_COLOUR[28], SERIES_COLOUR[27]],
        ),
        legend=alt.Legend(orient="top", title=None, symbolType="circle") if show_legend else None,
    )
    y = alt.Y("lane_y:Q", scale=y_scale, axis=y_axis)
    zero = (
        alt.Chart(pl.DataFrame({"x": [0.0]}))
        .mark_rule(color="#222222", strokeDash=[4, 3])
        .encode(x=alt.X("x:Q", scale=x_scale))  # ty: ignore[missing-attribute]
    )
    bars = (
        alt.Chart(lane)
        .mark_rule(strokeWidth=2)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("lower:Q", scale=x_scale, title=None), x2="upper:Q", y=y, color=colour
        )
    )
    dots = (
        alt.Chart(lane)
        .mark_circle(size=70, opacity=1, aria=False)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X(
                "point:Q",
                scale=x_scale,
                axis=alt.Axis(
                    title="CRPS change (points of effective capacity; negative is better)",
                    grid=True,
                    gridColor="#EAEAEA",
                ),
            ),
            y=y,
            color=colour,
        )
    )
    sealed = (
        alt.Chart(lane.filter(pl.col("sealed_point").is_not_null()))
        .mark_point(shape="diamond", size=90, filled=False, strokeWidth=2, aria=False)
        .encode(x=alt.X("sealed_point:Q", scale=x_scale), y=y, color=colour)  # ty: ignore[missing-attribute]
    )
    return alt.layer(stripe_layer, zero, bars, dots, sealed).properties(
        width=PLOT_WIDTH, height=height, title=panel_title(text=title)
    )


def figure_crps_by_lead_band() -> None:
    """Draw the CRPS change by lead band of the GSP tests, with intervals and sealed points."""
    table = gsp_plain_terms()
    panels = []
    excluding_zero = 0
    hit_series: set[int] = set()
    cells = 0
    for i, (pair, title, _arm) in enumerate(FIGURE_PANELS):
        frame = table.filter(
            pl.col("pair") == pair, pl.col("window").is_in(core.BAND_NAMES)
        ).with_columns(
            band_i=pl.col("window").replace_strict(
                {b: j for j, b in enumerate(core.BAND_NAMES)}, return_dtype=pl.Int64
            )
        )
        if "sealed_point" not in frame.columns:
            frame = frame.with_columns(sealed_point=pl.lit(None, dtype=pl.Float64))
        cells += frame.height
        clear = frame.filter((pl.col("upper") < 0) | (pl.col("lower") > 0))
        excluding_zero += clear.height
        hit_series |= set(clear["series"].to_list())
        panels.append(interval_panel(frame=frame, title=title, show_legend=i == 0))
    stacked = alt.vconcat(*panels, spacing=26).resolve_scale(x="independent")
    chart = titled(
        chart=stacked,  # ty: ignore[invalid-argument-type]
        title=(
            f"The interval excludes zero in only {excluding_zero} of {cells} cells, "
            f"all at series {', '.join(str(x) for x in sorted(hit_series))}"
        ),
        subtitle=(
            "Change in 13-level CRPS in points of effective capacity (negative is better), "
            "development origins 2025-12 to 2026-06. Dot and line: estimate and 98.75% interval "
            "(month-block bootstrap plus seed jackknife). Diamond: the sealed block 2026-07 to "
            "2026-10 (arm R only; none for test 2). Dashed line: no change. The change is 0 by "
            "construction for A1 from lead 5.5 days and for the previous-day blend before lead "
            "3 days."
        ),
    )
    save(chart=chart, name="crps_change_by_lead_band")


# ------------------------------------------------------------------------------ figure 2 to 4


def read_fits() -> pl.DataFrame:
    """Return the stored fitted numbers of the development block."""
    return report.read_table(block="dev", name="fits")


def figure_a1_weights_and_shift(*, examples: dict[str, np.ndarray]) -> None:
    """Draw A1's fitted weights by month and the recent-error shift of every origin."""
    fits = read_fits().filter(pl.col("name").str.starts_with("a1_w_"))
    knot_days = [*(core.KNOTS_H / 24.0), core.ZERO_H / 24.0]
    paths = []
    for row in (
        fits.group_by(["series", "month"])
        .agg(pl.col("name"), pl.col("value"))
        .iter_rows(named=True)
    ):
        by_name = dict(zip(row["name"], row["value"], strict=True))
        values = [by_name[f"a1_w_{k}"] for k in range(len(core.KNOTS_H))]
        points = [(0.0, values[0]), *zip(knot_days, [*values, 0.0], strict=True)]
        paths += [
            {"series": row["series"], "month": row["month"], "lead_day": d, "weight": w}
            for d, w in points
        ]
    frame = pl.DataFrame(paths)
    mean = (
        frame.group_by(["series", "lead_day"]).agg(weight=pl.col("weight").mean()).sort("lead_day")
    )
    panels = []
    for series in run.SERIES:
        thin = (
            alt.Chart(frame.filter(pl.col("series") == series))
            .mark_line(color=SERIES_COLOUR[series], opacity=0.35, strokeWidth=1.5)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X(
                    "lead_day:Q",
                    scale=alt.Scale(domain=[0, 7]),
                    axis=alt.Axis(
                        values=list(range(8)),
                        format="d",
                        title="Lead (days after the 12:00 UTC stamp)",
                    ),
                ),
                y=alt.Y(
                    "weight:Q",
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(title="Weight on the recent error"),
                ),
                detail="month:N",
            )
        )
        thick = (
            alt.Chart(mean.filter(pl.col("series") == series))
            .mark_line(color=SERIES_COLOUR[series], strokeWidth=3.5)
            .encode(x="lead_day:Q", y="weight:Q")  # ty: ignore[missing-attribute]
        )
        panels.append(
            alt.layer(thin, thick).properties(
                width=PLOT_WIDTH, height=150, title=panel_title(text=LABEL[series])
            )
        )
    shift_rows = []
    for (series, _month), data in examples_by_key(examples=examples).items():
        origin = data["origin_us"]
        for o, s in zip(origin, data["s1"], strict=True):
            shift_rows.append(
                {
                    "series": series,
                    "origin": datetime.fromtimestamp(int(o) / 1e6, UTC),
                    "shift": float(s) * 100.0,
                }
            )
    shifts = pl.DataFrame(shift_rows).with_columns(
        series_name=pl.col("series").replace_strict({28: "Series 28", 27: "Series 27"})
    )
    shift_chart = (
        alt.Chart(shifts)
        .mark_line(point=alt.OverlayMarkDef(size=18, filled=True), strokeWidth=1, aria=False)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("origin:T", axis=alt.Axis(format="%b %Y", title="Origin day", tickCount=7)),
            y=alt.Y("shift:Q", axis=alt.Axis(title="Shift s (points of capacity)")),
            color=alt.Color(
                "series_name:N",
                scale=alt.Scale(
                    domain=["Series 28", "Series 27"],
                    range=[SERIES_COLOUR[28], SERIES_COLOUR[27]],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
        )
        .properties(
            width=PLOT_WIDTH, height=170, title=panel_title(text="The shift s of each origin")
        )
    )
    zero = (
        alt.Chart(pl.DataFrame({"y": [0.0]}))
        .mark_rule(color="#222222", strokeDash=[4, 3])
        .encode(y="y:Q")  # ty: ignore[missing-attribute]
    )
    shift_panel = alt.layer(shift_chart, zero)
    top = float(shifts["shift"].abs().max())  # ty: ignore[invalid-argument-type]
    chart = titled(
        chart=alt.vconcat(*panels, shift_panel, spacing=24).resolve_scale(color="independent"),  # ty: ignore[invalid-argument-type]
        title=(
            "The weight on the last 3 days' error stays at 0.6 to 0.9 for 4.5 days at series 28 "
            "but fades within 2 days at series 27"
        ),
        subtitle=(
            "Top two panels: weight w(lead) on the mean error of the last 3 days, as fitted on "
            "earlier months, one thin line per development month and the thick line their mean "
            "(the weight falls to 0 at 5.5 days by construction). Bottom panel: the shift s, the "
            "mean error of the 72 hours before 05:30 UTC on each origin day, in points of "
            "effective "
            f"capacity (the largest is {top:.1f} points)."
        ),
    )
    save(chart=chart, name="a1_weights_and_shift")


def figure_a1_null() -> None:
    """Draw the permutation-null histogram of A1's change, with A1's change marked."""
    null = report.read_table(block="dev", name="null")
    jack = report.read_table(block="dev", name="jack")
    panels = []
    for series in run.SERIES:
        pooled = (
            null.filter(pl.col("series") == series)
            .group_by("perm")
            .agg(diff=pl.col("diff_sum").sum(), rows=pl.col("rows").sum())
            .with_columns(change=pl.col("diff") / pl.col("rows"))
        )
        a1 = report.contrast(jack=jack, pair="A1-R", window="E1", series=series)["point"]
        low, high = np.percentile(pooled["change"].to_numpy(), [2.5, 97.5])
        x_domain = padded_domain(
            low=min(float(pooled["change"].to_numpy().min()), a1),  # ty: ignore[invalid-argument-type]
            high=max(float(pooled["change"].to_numpy().max()), a1),  # ty: ignore[invalid-argument-type]
            include_zero=True,
        )
        histogram = (
            alt.Chart(pooled)
            .mark_bar(color=REFERENCE_COLOUR, opacity=0.6)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X(
                    "change:Q",
                    bin=alt.Bin(step=0.01),
                    scale=alt.Scale(domain=x_domain, nice=False),
                    axis=alt.Axis(
                        title="CRPS change at lead days 0 to 3 (points; negative is better)"
                    ),
                ),
                y=alt.Y("count():Q", axis=alt.Axis(title="Shuffled shifts (of 200)")),
            )
        )
        marks = pl.DataFrame(
            {
                "x": [a1, float(low), float(high)],
                "what": ["A1, the real shift", "Null 2.5th percentile", "Null 97.5th percentile"],
            }
        )
        rules = (
            alt.Chart(marks)
            .mark_rule(strokeWidth=2.5)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X("x:Q", scale=alt.Scale(domain=x_domain, nice=False)),
                color=alt.Color(
                    "what:N",
                    scale=alt.Scale(
                        domain=[
                            "A1, the real shift",
                            "Null 2.5th percentile",
                            "Null 97.5th percentile",
                        ],
                        range=[ocf_theme.BRAND_ORANGE, "#222222", "#222222"],
                    ),
                    legend=alt.Legend(orient="top", title=None)
                    if series == run.SERIES[0]
                    else None,
                ),
                strokeDash=alt.StrokeDash(
                    "what:N",
                    scale=alt.Scale(
                        domain=[
                            "A1, the real shift",
                            "Null 2.5th percentile",
                            "Null 97.5th percentile",
                        ],
                        range=[[1, 0], [4, 3], [4, 3]],
                    ),
                    legend=None,
                ),
            )
        )
        verdict = "beyond the null" if a1 < low else "inside the null"
        panels.append(
            alt.layer(histogram, rules).properties(
                width=PLOT_WIDTH,
                height=170,
                title=panel_title(text=f"{LABEL[series]}: A1's change is {verdict}"),
            )
        )
    chart = titled(
        chart=alt.vconcat(*panels, spacing=24),
        title=(
            "At series 28 a shuffled shift gains as much as the real shift; at series 27 "
            "the real shift does better"
        ),
        subtitle=(
            "Each bar counts how many of 200 shuffles of the shift across the origins of the same "
            "month give that CRPS change at lead days 0 to 3 (the fitted weights are kept). "
            "Orange line: the real shift's change. Dashed lines: the middle 95% of the shuffles. "
            "Development origins 2025-12 to 2026-06."
        ),
    )
    save(chart=chart, name="a1_permutation_null")


def heat_panel(
    *,
    frame: pl.DataFrame,
    x_title: str,
    y_title: str | None,
    y_labels: list[str],
    title: str,
    height: int,
    x_values: list[str] | None = None,
    max_value: float = 1.0,
    size: int = 12,
) -> Panel:
    """Return a heat map of a weight by month (x) and band (y), with the value written in each cell.

    Args:
        frame: Columns `month`, `band_i`, and `value`.
        x_title: The x axis title.
        y_title: The y axis title.
        y_labels: The names of the rows, in order of `band_i`.
        title: The panel's title.
        height: The panel height in pixels.
        x_values: The x categories, in order.
        max_value: The value at the darkest cell.
        size: The font size of the cell text.

    Returns:
        The panel.
    """
    x = alt.X(
        "month:N",
        sort=x_values or alt.SortField("month"),
        axis=alt.Axis(title=x_title, labelAngle=0),
    )
    y = alt.Y(
        "band_i:O",
        axis=alt.Axis(title=y_title, labelExpr=row_label_expression(labels=y_labels)),
    )
    base_chart = alt.Chart(frame).encode(x=x, y=y)  # ty: ignore[missing-attribute]
    rect = base_chart.mark_rect(stroke="white").encode(  # ty: ignore[missing-attribute]
        color=alt.Color(
            "value:Q",
            scale=alt.Scale(domain=[0, max_value], range=["#FFFFFF", ocf_theme.DATA_BLUE]),
            legend=None,
        )
    )
    text = base_chart.mark_text(fontSize=size).encode(  # ty: ignore[missing-attribute]
        text=alt.Text("value:Q", format=".1f"),
        color=alt.condition(
            alt.datum.value > 0.55 * max_value, alt.value("white"), alt.value("#222222")
        ),
    )
    return (rect + text).properties(width=PLOT_WIDTH, height=height, title=panel_title(text=title))


def figure_blend_weights() -> None:
    """Draw test 2's weight on the stitched MSA by month and lead band."""
    fits = read_fits().filter(pl.col("test") == "2", pl.col("name").str.starts_with("blend_w_"))
    labels = ["Days 0 to 2", "Days 3 to 6", "Days 7 to 13"]
    panels = []
    low_folds = {}
    for series in run.SERIES:
        frame = fits.filter(pl.col("series") == series).with_columns(
            band_i=pl.col("name").str.replace("blend_w_", "").cast(pl.Int64), value=pl.col("value")
        )
        low_folds[series] = int(
            (frame.group_by("month").agg(top=pl.col("value").max())["top"] < 0.2).sum()
        )
        panels.append(
            heat_panel(
                frame=frame,
                x_title="Origin month",
                y_title=None,
                y_labels=labels,
                title=f"{LABEL[series]}",
                height=110,
                x_values=list(DEV_MONTH_LABELS),
            )
        )
    chart = titled(
        chart=alt.vconcat(*panels, spacing=22),
        title="The blend weights the stitched MSA in most months and bands, and does not collapse",
        subtitle=(
            "Weight on the seam-stitched axial-attention network (MSA, experiment 761's M1-st) in "
            "the quantile average with arm R, fitted on earlier months only, by origin month and "
            "lead band (0 is all arm R, 1 is all MSA). Dark cells give the MSA the most weight. A "
            "fold collapses if every weight is below 0.2: that happens in "
            f"{low_folds[28]} of 7 months at series 28 and {low_folds[27]} of 7 at series 27."
        ),
    )
    save(chart=chart, name="blend_weight_on_msa")


def figure_u_by_lead_day() -> None:
    """Draw test 4's fitted weight u on the previous day's forecast by lead day and month."""
    fits = read_fits().filter(pl.col("test") == "4", pl.col("name").str.starts_with("u_day_"))
    fits = fits.filter(~pl.col("name").str.starts_with("u_day_m1st"))
    panels = []
    for series in run.SERIES:
        frame = fits.filter(pl.col("series") == series).with_columns(
            lead_day=pl.col("name").str.replace("u_day_", "").cast(pl.Int64),
            value=pl.col("value"),
        )
        x = alt.X("lead_day:O", axis=alt.Axis(title="Lead day", labelAngle=0))
        y = alt.Y("month:N", sort=list(DEV_MONTH_LABELS), axis=alt.Axis(title=None))
        base_chart = alt.Chart(frame).encode(x=x, y=y)  # ty: ignore[missing-attribute]
        rect = base_chart.mark_rect(stroke="white").encode(  # ty: ignore[missing-attribute]
            color=alt.Color(
                "value:Q",
                scale=alt.Scale(domain=[0, 0.5], range=["#FFFFFF", ocf_theme.DATA_PURPLE]),
                legend=None,
            )
        )
        text = base_chart.mark_text(fontSize=9).encode(  # ty: ignore[missing-attribute]
            text=alt.Text("value:Q", format=".1f"),
            color=alt.condition(alt.datum.value > 0.3, alt.value("white"), alt.value("#222222")),
        )
        panels.append(
            (rect + text).properties(
                width=PLOT_WIDTH, height=130, title=panel_title(text=LABEL[series])
            )
        )
    chart = titled(
        chart=alt.vconcat(*panels, spacing=22),
        title="The fitted weight on the previous day's forecast varies by lead day and by month",
        subtitle=(
            "Weight u on the previous day's forecast for the same valid time, in the average with "
            "the newest forecast, fitted on earlier months only, by lead day (columns) and origin "
            "month (rows). 0 keeps the newest forecast; 0.5 is the largest weight searched. Lead "
            "days 0 to 2 are fixed at 0."
        ),
    )
    save(chart=chart, name="previous_day_weight_u")


# ------------------------------------------------------------------------------ examples


def recompute_states() -> dict[str, np.ndarray]:
    """Run arm R's states over the development months again and return the scored origins' arrays.

    Returns:
        Flat dict keyed `"{series}/{month}/{field}"`. Fields: `origin_us`, `y` (origins x 672), `s1`
        (the shift of each origin), and for each arm in `EXAMPLE_ARMS` the 5, 50, and 95% quantiles
        (origins x 672 x 3, NaN where an arm does not cover a row). The weights that the states
        fitted are checked against the stored fits.
    """
    truth = pl.read_parquet(run.TRUTH_PATH).filter(
        pl.col("valid_time") < pl.lit(datetime.fromtimestamp(run.DEV_TRUTH_END_US / 1e6, UTC))
    )
    r_states = {s: run.RState() for s in run.SERIES}
    b_states = {s: run.BlendState() for s in run.SERIES}
    out: dict[str, np.ndarray] = {}
    stored = read_fits()
    worst = {"a1_w": 0.0, "u_day": 0.0, "blend_w": 0.0}
    for month in run.DEV_MONTHS:
        keys_full, stack_full = run.read_arm_r_month(month=month)
        keys = keys_full.filter(pl.Series(run.scored_window(keys=keys_full)))
        ctx = run.month_context(month=month, keys=keys, truth=truth)
        msa = run761.read_seed_stack(arm="M1", fold=month)
        for series in run.SERIES:
            sm = run.build_series_month(
                series=series, keys_full=keys_full, y=ctx["y"], stack_full=stack_full, msa=msa
            )
            q_full = run.avg_r(stack=sm.stack_full, deleted=run.NO_DELETION)
            step = run.RState.step(r_states[series], sm=sm, q_full=q_full)
            q = q_full[sm.window_rows]
            arms = {"R": q, "A1": step["arms"]["A1"], "D1": step["arms"]["D1"]}
            b_weights = None
            if sm.stack_m is not None and sm.common_r is not None:
                q_m = run.m1_stitched(stack_m=sm.stack_m, deleted=run.NO_DELETION)
                common, b = run.common_scenario(sm=sm, q_r=q, q_m=q_m, state=b_states[series])
                full = np.full(q.shape, np.nan)
                full[sm.common_r] = common["B1"]
                arms["B1"] = full
                b_weights = b["weights"]
            if month not in run.DEV_SCORED:
                continue
            check_fits(
                stored=stored, series=series, month=month, step=step, b_weights=b_weights,
                worst=worst,
            )  # fmt: skip
            n = len(sm.y) // base.WINDOW
            if n * base.WINDOW != len(sm.y):
                msg = f"{month} series {series}: the rows do not form whole windows"
                raise ValueError(msg)
            prefix = f"{series}/{month}"
            out[f"{prefix}/origin_us"] = sm.origin_us.reshape(n, base.WINDOW)[:, 0]
            out[f"{prefix}/y"] = sm.y.reshape(n, base.WINDOW)
            out[f"{prefix}/s1"] = step["s1_origin"]
            for name in EXAMPLE_ARMS:
                if name in arms:
                    out[f"{prefix}/{name}"] = (
                        arms[name][:, list(QUANTILE_COLUMNS)]
                        .reshape(n, base.WINDOW, 3)
                        .astype(np.float32)
                    )
                else:
                    out[f"{prefix}/{name}"] = np.full((n, base.WINDOW, 3), np.nan, dtype=np.float32)
        print(f"{month} recomputed", flush=True)
    print(f"largest gap to the stored fits (should be about 0): {worst}")
    return out


def check_fits(
    *,
    stored: pl.DataFrame,
    series: int,
    month: str,
    step: dict[str, Any],
    b_weights: np.ndarray | None,
    worst: dict[str, float],
) -> None:
    """Compare the weights a rerun fitted with the stored fits, and keep the largest gap."""
    rows = stored.filter(pl.col("series") == series, pl.col("month") == month)

    def vector(prefix: str, count: int) -> np.ndarray:
        values = {r["name"]: r["value"] for r in rows.iter_rows(named=True)}
        return np.array([values[f"{prefix}_{i}"] for i in range(count)])

    pairs = {"a1_w": (step["w1"], 5), "u_day": (step["u"], core.N_LEAD_DAYS)}
    if b_weights is not None:
        pairs["blend_w"] = (b_weights, len(core.BLEND_BANDS_H))
    for prefix, (mine, count) in pairs.items():
        gap = float(np.abs(vector(prefix, count) - mine).max())
        worst[prefix] = max(worst[prefix], gap)


def examples_by_key(
    *, examples: dict[str, np.ndarray]
) -> dict[tuple[int, str], dict[str, np.ndarray]]:
    """Group the flat cache keys into one dict of arrays per series and month."""
    grouped: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    for key, value in examples.items():
        series, month, field = key.split("/")
        grouped.setdefault((int(series), month), {})[field] = value
    return grouped


def load_examples(*, refresh: bool) -> dict[str, np.ndarray]:
    """Return the recomputed arrays of every scored origin, from the cache unless `refresh`."""
    if CACHE_PATH.exists() and not refresh:
        with np.load(CACHE_PATH) as data:
            return {k: data[k] for k in data.files}
    examples = recompute_states()
    np.savez_compressed(CACHE_PATH, **examples)  # ty: ignore[invalid-argument-type]
    return examples


def origin_table(*, examples: dict[str, np.ndarray]) -> pl.DataFrame:
    """Return one row per scored origin: series, month, index, date, shift, and reading coverage."""
    records = []
    for (series, month), data in examples_by_key(examples=examples).items():
        for i, o in enumerate(data["origin_us"]):
            y = data["y"][i]
            origin = datetime.fromtimestamp(int(o) / 1e6, UTC)
            records.append(
                {
                    "series": series,
                    "month": month,
                    "index": i,
                    "date": origin.strftime("%Y-%m-%d"),
                    "shift": float(data["s1"][i]) * 100.0,
                    "coverage_day": float(np.isfinite(y[:DAY_AHEAD_STEPS]).mean()),
                    "coverage_window": float(np.isfinite(y).mean()),
                    "has_b1": bool(np.isfinite(data["B1"][i]).all()),
                }
            )
    return pl.DataFrame(records)


def choose_examples(*, table: pl.DataFrame, series: int) -> list[tuple[str, dict[str, Any]]]:
    """Return the labelled example origins of a series: the shift extremes, a calm day, two seasons.

    The origins of one series are taken in this order: the largest positive shift, the largest
    negative shift, the smallest non-zero shift (a calm day), the winter day, and the summer day
    (the two dates of experiment 761's examples). An origin with fewer readings than
    `MIN_EXAMPLE_COVERAGE` in the day-ahead or the 14-day window is skipped, and an origin already
    chosen is not chosen again.
    """
    usable = table.filter(
        pl.col("series") == series,
        pl.col("coverage_day") >= MIN_EXAMPLE_COVERAGE,
        pl.col("coverage_window") >= MIN_EXAMPLE_COVERAGE,
    )
    nonzero = usable.filter(pl.col("shift") != 0.0)
    picks: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()

    def add(label: str, candidates: pl.DataFrame) -> None:
        for row in candidates.iter_rows(named=True):
            if row["date"] not in seen:
                seen.add(row["date"])
                picks.append((label, row))
                return

    add("largest positive shift", nonzero.sort("shift", descending=True))
    add("largest negative shift", nonzero.sort("shift"))
    add("calm: smallest non-zero shift", nonzero.with_columns(a=pl.col("shift").abs()).sort("a"))
    add("winter", usable.filter(pl.col("date") == FIXED_EXAMPLES["winter"]))
    add("summer", usable.filter(pl.col("date") == FIXED_EXAMPLES["summer"]))
    return picks


def forecast_panel(
    *,
    lead_h: np.ndarray,
    y: np.ndarray,
    reference: np.ndarray,
    arm: np.ndarray,
    colour: str,
    title: str,
    x_domain: tuple[float, float],
    x_ticks: list[float],
    seams: list[float],
    height: int,
    y_domain: tuple[float, float],
    x_title: str | None,
) -> Panel:
    """Return one panel: arm R (grey) and a corrected arm (colour), median and 5 to 95% band.

    Args:
        lead_h: Hours from the 12:00 UTC stamp of each half-hour.
        y: The readings (NaN where none), points of capacity.
        reference: Arm R's 5, 50, and 95% quantiles, shape (half-hours, 3), in share of capacity.
        arm: The corrected arm's quantiles, same shape.
        colour: The corrected arm's colour.
        title: The panel's title.
        x_domain: The hours drawn.
        x_ticks: The x axis ticks.
        seams: The lead hours of the 12:00 UTC seams.
        height: The panel's height.
        y_domain: The y axis range, shared by the panels of a figure.
        x_title: The x axis title, or None to leave the axis untitled.

    Returns:
        The panel.
    """
    ref, new = reference * 100.0, arm * 100.0
    frame = pl.DataFrame(
        {
            "h": lead_h, "y": y * 100.0,
            "r05": ref[:, 0], "r50": ref[:, 1], "r95": ref[:, 2],
            "a05": new[:, 0], "a50": new[:, 1], "a95": new[:, 2],
        }
    )  # fmt: skip
    x = alt.X(
        "h:Q",
        scale=alt.Scale(domain=list(x_domain), nice=False),
        axis=alt.Axis(values=x_ticks, title=x_title, grid=False, labels=True),
    )
    y_scale = alt.Scale(domain=list(y_domain), nice=False)
    y_axis = alt.Axis(title="Points of capacity")
    band_r = (
        alt.Chart(frame)
        .mark_area(color=REFERENCE_COLOUR, opacity=0.22)
        .encode(x=x, y=alt.Y("r05:Q", scale=y_scale, axis=y_axis), y2="r95:Q")  # ty: ignore[missing-attribute]
    )
    band_a = (
        alt.Chart(frame)
        .mark_area(color=colour, opacity=0.28)
        .encode(x=x, y=alt.Y("a05:Q", scale=y_scale, axis=y_axis), y2="a95:Q")  # ty: ignore[missing-attribute]
    )
    line_r = (
        alt.Chart(frame)
        .mark_line(color=REFERENCE_COLOUR, strokeWidth=2)
        .encode(x=x, y=alt.Y("r50:Q", scale=y_scale, axis=y_axis))  # ty: ignore[missing-attribute]
    )
    line_a = (
        alt.Chart(frame)
        .mark_line(color=colour, strokeWidth=2)
        .encode(x=x, y=alt.Y("a50:Q", scale=y_scale, axis=y_axis))  # ty: ignore[missing-attribute]
    )
    readings = (
        alt.Chart(frame.filter(pl.col("y").is_not_null() & pl.col("y").is_not_nan()))
        .mark_circle(color=READING_COLOUR, size=9, opacity=0.9, aria=False)
        .encode(x=x, y=alt.Y("y:Q", scale=y_scale, axis=y_axis))  # ty: ignore[missing-attribute]
    )
    rules = (
        alt.Chart(pl.DataFrame({"h": seams}))
        .mark_rule(color="#222222", strokeDash=[3, 3], opacity=0.6)
        .encode(x=alt.X("h:Q", scale=alt.Scale(domain=list(x_domain), nice=False)))  # ty: ignore[missing-attribute]
    )
    return alt.layer(band_r, band_a, line_r, line_a, readings, rules).properties(
        width=PLOT_WIDTH, height=height, title=panel_title(text=title)
    )


def example_figure(
    *, data: dict[str, np.ndarray], index: int, series: int, why: str, date: str, day_ahead: bool
) -> alt.TopLevelMixin:
    """Return the day-ahead or the 14-day figure of one origin, one panel per corrected arm."""
    steps = DAY_AHEAD_STEPS if day_ahead else base.WINDOW
    lead_h = np.arange(steps) * 0.5
    y = data["y"][index, :steps].astype(np.float64)
    reference = data["R"][index, :steps]
    arms = [a for a in ("A1", "B1", "D1") if np.isfinite(data[a][index, :steps]).all()]
    differences = {
        a: float(np.nanmax(np.abs(data[a][index, :steps, 1] - reference[:, 1])) * 100.0)
        for a in arms
    }
    all_values = np.concatenate(
        [
            reference.ravel() * 100.0,
            *[data[a][index, :steps].ravel() * 100.0 for a in arms],
            y[np.isfinite(y)] * 100.0,
        ]
    )
    spread = float(all_values.max() - all_values.min())
    y_domain = (float(all_values.min() - 0.05 * spread), float(all_values.max() + 0.05 * spread))
    if day_ahead:
        x_domain, ticks, seams = (0.0, 48.0), [0.0, 12.0, 24.0, 36.0, 48.0], [24.0]
    else:
        x_domain = (0.0, 336.0)
        ticks = [48.0 * k for k in range(8)]
        seams = [24.0 * k for k in range(1, 14)]
    panels = []
    for i, arm in enumerate(arms):
        panel = forecast_panel(
            x_title="Hours after 12:00 UTC on the origin day" if i == len(arms) - 1 else None,
            lead_h=lead_h, y=y, reference=reference, arm=data[arm][index, :steps],
            colour=ARM_COLOUR[arm], title=ARM_NAME[arm] + " against arm R (grey)",
            x_domain=x_domain, x_ticks=ticks, seams=seams, height=115 if day_ahead else 100,
            y_domain=y_domain,
        )  # fmt: skip
        panels.append(panel)
    stacked = alt.vconcat(*panels, spacing=14)
    biggest = max(differences.values()) if differences else 0.0
    span = "the first 48 hours" if day_ahead else "all 14 days"
    return titled(
        chart=stacked,
        title=(
            f"{LABEL[series]}, origin {date} ({why}): over {span}, the corrected medians differ "
            f"from arm R's by up to {biggest:.1f} points"
        ),
        subtitle=(
            "Median and 5 to 95% band of arm R (grey) and of each corrected forecast (colour), "
            "against the cleaned readings (black dots), in points of effective capacity. The "
            "x axis counts hours from 12:00 UTC on the origin day, so every multiple of 24 is a "
            "12:00 UTC seam, marked with a dashed line."
            + ("" if len(arms) == 3 else " The MSA blend is missing where the MSA has no forecast.")
        ),
    )


def figure_examples(*, examples: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Draw the day-ahead and 14-day example figures; return a record of the origins drawn."""
    table = origin_table(examples=examples)
    grouped = examples_by_key(examples=examples)
    drawn = []
    for series in run.SERIES:
        for why, row in choose_examples(table=table, series=series):
            data = grouped[(series, row["month"])]
            for day_ahead, suffix in ((True, "day_ahead"), (False, "14_day")):
                chart = example_figure(
                    data=data, index=row["index"], series=series, why=why, date=row["date"],
                    day_ahead=day_ahead,
                )  # fmt: skip
                stem = why.split(":")[0].replace(" ", "_")
                save(chart=chart, name=f"example_s{series}_{row['date']}_{stem}_{suffix}")
            drawn.append({"series": series, "why": why, "date": row["date"], "shift": row["shift"]})
    return drawn


# ------------------------------------------------------------------------------ smoothness


def dot_rows(
    *, frame: pl.DataFrame, value: str, colour_field: str, colour_scale: alt.Scale, title: str,
    x_title: str, row_labels: list[str], height: int, legend: bool,
) -> Panel:  # fmt: skip
    """Return one panel of dots on striped rows: one row per arm, a lane per colour group."""
    n = len(row_labels)
    y_scale = alt.Scale(domain=[n - 0.5, -0.5])
    y_axis = alt.Axis(
        values=list(range(n)),
        labelExpr=row_label_expression(labels=row_labels),
        title=None, grid=False, ticks=False, domain=False,
    )  # fmt: skip
    stripes = pl.DataFrame(
        {"low": [i - 0.5 for i in range(n) if i % 2], "high": [i + 0.5 for i in range(n) if i % 2]}
    )
    stripe_layer = (
        alt.Chart(stripes)
        .mark_rect(color="#EDEDED")
        .encode(  # ty: ignore[missing-attribute]
            y=alt.Y("low:Q", scale=y_scale, axis=y_axis),
            y2="high:Q",
            x=alt.value(0),
            x2=alt.value(PLOT_WIDTH),
        )
    )
    dots = (
        alt.Chart(frame)
        .mark_circle(size=70, opacity=1, aria=False)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X(
                f"{value}:Q",
                axis=alt.Axis(title=x_title, grid=True, gridColor="#EAEAEA"),
                scale=alt.Scale(zero=True),
            ),
            y=alt.Y("row_y:Q", scale=y_scale, axis=y_axis),
            color=alt.Color(
                f"{colour_field}:N",
                scale=colour_scale,
                legend=alt.Legend(orient="top", title=None) if legend else None,
            ),
        )
    )
    return alt.layer(stripe_layer, dots).properties(
        width=PLOT_WIDTH, height=height, title=panel_title(text=title)
    )


ARM_ROW_LABELS: Final[dict[str, str]] = {
    "R": "R (arm R)",
    "A1": "A1 (shifted)",
    "A3": "A3 (stale shift)",
    "D1": "D1 (previous-day blend)",
    "R_c": "R on MSA rows",
    "M1st": "M1-st (stitched MSA)",
    "B1": "B1 (MSA blend)",
    "better": "better member",
}


def figure_smoothness() -> None:
    """Draw the seam excess and the issue-to-issue change by arm."""
    dev = {
        "seam": report.read_table(block="dev", name="seam"),
        "issue": report.read_table(block="dev", name="issue"),
    }
    seam = report.seam_table(seam=dev["seam"])
    issue = report.issue_table(issue=dev["issue"])
    order = [
        ("R", "R"), ("R", "A1"), ("R", "A3"), ("R", "D1"),
        ("common", "R_c"), ("common", "M1st"), ("common", "B1"), ("common", "better"),
    ]  # fmt: skip
    labels = [ARM_ROW_LABELS[a] for _, a in order]
    row_of = {(u, a): i for i, (u, a) in enumerate(order)}

    def with_rows(frame: pl.DataFrame) -> pl.DataFrame:
        keep = frame.filter(
            pl.struct("universe", "arm").map_elements(
                lambda s: (s["universe"], s["arm"]) in row_of, return_dtype=pl.Boolean
            )
        )
        return keep.with_columns(
            row_i=pl.struct("universe", "arm").map_elements(
                lambda s: row_of[(s["universe"], s["arm"])], return_dtype=pl.Int64
            )
        )

    seam_frame = with_rows(seam).with_columns(
        row_y=pl.col("row_i") + pl.when(pl.col("series") == 28).then(-0.17).otherwise(0.17),
        series_name=pl.col("series").replace_strict({28: "Series 28", 27: "Series 27"}),
    )
    series_scale = alt.Scale(
        domain=["Series 28", "Series 27"], range=[SERIES_COLOUR[28], SERIES_COLOUR[27]]
    )
    panels = [
        dot_rows(
            frame=seam_frame,
            value="seam_excess",
            colour_field="series_name",
            colour_scale=series_scale,
            title="Seam excess of the median at 12:00 UTC",
            x_title="Seam excess (points of capacity; smaller is smoother)",
            row_labels=labels,
            height=290,
            legend=True,
        )
    ]
    band_scale = alt.Scale(
        domain=[BAND_LABELS[b] for b in core.BAND_NAMES],
        range=[
            ocf_theme.DATA_BLUE,
            ocf_theme.DATA_SKY,
            ocf_theme.BRAND_ORANGE,
            ocf_theme.DATA_PURPLE,
        ],
    )
    lane = {BAND_LABELS[b]: -0.27 + 0.18 * i for i, b in enumerate(core.BAND_NAMES)}
    for series in run.SERIES:
        part = with_rows(
            issue.filter(pl.col("series") == series, pl.col("window").is_in(core.BAND_NAMES))
        ).with_columns(
            band=pl.col("window").replace_strict(BAND_LABELS),
        )
        part = part.with_columns(
            row_y=pl.col("row_i") + pl.col("band").replace_strict(lane, return_dtype=pl.Float64)
        )
        panels.append(
            dot_rows(
                frame=part,
                value="median_change",
                colour_field="band",
                colour_scale=band_scale,
                title=f"Median change of the q50 between consecutive issues, {LABEL[series]}",
                x_title="Median absolute change (points of capacity; smaller is steadier)",
                row_labels=labels,
                height=290,
                legend=series == run.SERIES[0],
            )
        )
    chart = titled(
        chart=alt.vconcat(*panels, spacing=24).resolve_scale(color="independent"),  # ty: ignore[invalid-argument-type]
        title=(
            "The previous-day blend lowers the issue-to-issue change at lead days 7 to 14; the "
            "stitched MSA still has a seam excess"
        ),
        subtitle=(
            "Top: mean excess change of the median across the 12:00 UTC seams, development origins "
            "2025-12 to 2026-06. Below: median absolute change of the q50 between the forecasts of "
            "two consecutive origins for the same valid time, by lead band. Rows from R to D1 use "
            "all of arm R's rows; rows from R on MSA rows use the rows that arm R and the MSA "
            "share."
        ),
    )
    save(chart=chart, name="smoothness")


# ------------------------------------------------------------------------------ primary


def figure_primary_crps() -> None:
    """Draw the cold-night CRPS change of T1 and T2 per refit, group, and stratum."""
    readouts = pl.read_csv(PRIMARY_DIR / "report" / "readouts_development.csv").filter(
        pl.col("label") == "walk-forward",
        pl.col("stratum").is_in(PRIMARY_STRATA),
        pl.col("rows") > 0,
    )
    refits = ["2026-02", "2026-04", "pooled"]
    refit_labels = ["Refit 2026-02", "Refit 2026-04", "All refits"]
    lane_of = {
        ("six", "T1"): -0.27,
        ("six", "T2"): -0.09,
        ("eight", "T1"): 0.09,
        ("eight", "T2"): 0.27,
    }
    stratum_title = {
        "cold_forecast": "Cold nights by the forecast temperature (the stratum T1 acts on)",
        "cold_outcome": "Cold nights by the ERA5 temperature (experiment 754's slice)",
        "all": "All rows",
    }
    panels = []
    for stratum in PRIMARY_STRATA:
        part = readouts.filter(pl.col("stratum") == stratum, pl.col("refit").is_in(refits))
        part = part.with_columns(
            row_y=pl.col("refit").replace_strict({r: float(i) for i, r in enumerate(refits)})
            + pl.struct("group", "variant").map_elements(
                lambda s: lane_of[(s["group"], s["variant"])], return_dtype=pl.Float64
            ),
            series_name=pl.col("group").replace_strict(GROUP_LABEL),
            filled=pl.col("variant") == "T1",
        ).filter(pl.col("low").is_not_nan())
        part = part.with_columns(low=pl.col("low").clip(lower_bound=PRIMARY_AXIS_FLOOR))
        domain = padded_domain(
            low=float(part["low"].to_numpy().min()),
            high=float(part["high"].to_numpy().max()),
        )
        n = len(refits)
        y_scale = alt.Scale(domain=[n - 0.5, -0.5])
        y_axis = alt.Axis(
            values=list(range(n)), labelExpr=row_label_expression(labels=refit_labels),
            title=None, grid=False, ticks=False, domain=False,
        )  # fmt: skip
        x_scale = alt.Scale(domain=domain, nice=False)
        colour = alt.Color(
            "series_name:N",
            scale=alt.Scale(
                domain=[GROUP_LABEL["six"], GROUP_LABEL["eight"]],
                range=[GROUP_COLOUR["six"], GROUP_COLOUR["eight"]],
            ),
            legend=alt.Legend(orient="top", title=None) if stratum == PRIMARY_STRATA[0] else None,
        )
        stripe = (
            alt.Chart(pl.DataFrame({"low": [0.5], "high": [1.5]}))
            .mark_rect(color="#EDEDED")
            .encode(  # ty: ignore[missing-attribute]
                y=alt.Y("low:Q", scale=y_scale, axis=y_axis),
                y2="high:Q",
                x=alt.value(0),
                x2=alt.value(PLOT_WIDTH),
            )
        )
        zero = (
            alt.Chart(pl.DataFrame({"x": [0.0]}))
            .mark_rule(color="#222222", strokeDash=[4, 3])
            .encode(x=alt.X("x:Q", scale=x_scale))  # ty: ignore[missing-attribute]
        )
        y = alt.Y("row_y:Q", scale=y_scale, axis=y_axis)
        bars = (
            alt.Chart(part)
            .mark_rule(strokeWidth=2)
            .encode(x=alt.X("low:Q", scale=x_scale, title=None), x2="high:Q", y=y, color=colour)  # ty: ignore[missing-attribute]
        )
        dots = (
            alt.Chart(part)
            .mark_point(size=70, filled=True, opacity=1, aria=False)
            .encode(  # ty: ignore[missing-attribute]
                x=alt.X(
                    "crps_change:Q",
                    scale=x_scale,
                    axis=alt.Axis(
                        title="CRPS change (points; negative is better)",
                        grid=True,
                        gridColor="#EAEAEA",
                    ),
                ),
                y=y,
                color=colour,
                shape=alt.Shape(
                    "variant:N",
                    scale=alt.Scale(domain=["T1", "T2"], range=["circle", "square"]),
                    legend=alt.Legend(orient="top", title=None)
                    if stratum == PRIMARY_STRATA[0]
                    else None,
                ),
            )
        )
        panels.append(
            alt.layer(stripe, zero, bars, dots).properties(
                width=PLOT_WIDTH, height=170, title=panel_title(text=stratum_title[stratum])
            )
        )
    pooled = readouts.filter(
        pl.col("stratum") == "cold_forecast", pl.col("refit") == "pooled", pl.col("variant") == "T1"
    )
    six = float(pooled.filter(pl.col("group") == "six")["crps_change"][0])
    eight = float(pooled.filter(pl.col("group") == "eight")["crps_change"][0])
    chart = titled(
        chart=alt.vconcat(*panels, spacing=24).resolve_scale(x="independent", color="shared"),  # ty: ignore[invalid-argument-type]
        title=(
            f"The cold-night adjustment T1 lowers CRPS by {abs(six):.3f} points at the 6 signed-MW "
            f"Primaries and raises it by {eight:.2f} at the 8 MVA-only Primaries"
        ),
        subtitle=(
            "Pilot, not counted. CRPS of the adjusted forecast minus the served forecast P0 "
            "(points of effective capacity; negative is better), walk-forward development refits. "
            "Circle: T1, the cold-night shift and widening. Square: T2, the trailing 28-day "
            "residual "
            "shift. Line: 95% interval from 7-day origin blocks, drawn no lower than -1.5. Refit "
            "2026-06 has no cold-night rows."
        ),
    )
    save(chart=chart, name="primary_cold_night_crps")


def figure_primary_coverage() -> None:
    """Draw the share of cold-night readings below the q01 forecast, P0 against T1 and T2."""
    readouts = pl.read_csv(PRIMARY_DIR / "report" / "readouts_development.csv").filter(
        pl.col("label") == "walk-forward",
        pl.col("rows") > 0,
        pl.col("stratum").is_in(("cold_forecast", "cold_outcome")),
        pl.col("refit").is_in(("2026-02", "2026-04", "pooled")),
    )
    refits = ["2026-02", "2026-04", "pooled"]
    refit_labels = ["Refit 2026-02", "Refit 2026-04", "All refits"]
    lanes = {"P0 (served)": -0.27, "T1": -0.09, "T2": 0.09}
    colours = {
        "P0 (served)": REFERENCE_COLOUR, "T1": ocf_theme.BRAND_ORANGE, "T2": ocf_theme.DATA_PURPLE
    }  # fmt: skip
    panels = []
    for group in ("six", "eight"):
        for stratum, name in (("cold_forecast", "forecast-cold"), ("cold_outcome", "ERA5-cold")):
            part = readouts.filter(pl.col("group") == group, pl.col("stratum") == stratum)
            p0 = part.filter(pl.col("variant") == "T1").select(
                "refit", value=pl.col("below_q01_p0"), arm=pl.lit("P0 (served)")
            )
            new = part.select("refit", value=pl.col("below_q01_new"), arm=pl.col("variant"))
            both = pl.concat([p0, new]).with_columns(
                row_y=pl.col("refit").replace_strict({r: float(i) for i, r in enumerate(refits)})
                + pl.col("arm").replace_strict(lanes, return_dtype=pl.Float64),
                percent=pl.col("value") * 100.0,
            )
            panels.append(
                dot_like_panel(
                    frame=both,
                    labels=refit_labels,
                    colours=colours,
                    title=f"{GROUP_LABEL[group]}, {name} nights",
                    legend=group == "six" and stratum == "cold_forecast",
                )
            )
    pooled = readouts.filter(
        pl.col("stratum") == "cold_forecast", pl.col("refit") == "pooled", pl.col("variant") == "T1"
    )
    share = {
        g: (
            100.0 * float(pooled.filter(pl.col("group") == g)["below_q01_p0"][0]),
            100.0 * float(pooled.filter(pl.col("group") == g)["below_q01_new"][0]),
        )
        for g in ("six", "eight")
    }
    chart = titled(
        chart=alt.vconcat(*panels, spacing=18),
        title=(
            f"On forecast-cold nights T1 moves the share of readings below q01 from "
            f"{share['six'][0]:.1f}% to {share['six'][1]:.1f}% at the 6 signed-MW Primaries "
            f"and from {share['eight'][0]:.1f}% to {share['eight'][1]:.1f}% at the 8 MVA-only "
            "Primaries"
        ),
        subtitle=(
            "Share of cold-night readings below the forecast q01 (the target is 1%, the dashed "
            "line). P0: the served forecast. T1: shift and widening. T2: trailing residual shift. "
            "Refit 2026-04 holds only a few hundred cold rows, so its shares move by whole "
            "percentage points."
        ),
    )
    save(chart=chart, name="primary_cold_night_q01")


def dot_like_panel(
    *, frame: pl.DataFrame, labels: list[str], colours: dict[str, str], title: str, legend: bool
) -> Panel:
    """Return a small panel of dots on striped rows with a dashed target at 1%."""
    n = len(labels)
    y_scale = alt.Scale(domain=[n - 0.5, -0.5])
    y_axis = alt.Axis(
        values=list(range(n)), labelExpr=row_label_expression(labels=labels),
        title=None, grid=False, ticks=False, domain=False,
    )  # fmt: skip
    top = max(float(frame["percent"].to_numpy().max()) * 1.15, 1.5)  # ty: ignore[invalid-argument-type]
    x_scale = alt.Scale(domain=[0, top], nice=False)
    stripe = (
        alt.Chart(pl.DataFrame({"low": [0.5], "high": [1.5]}))
        .mark_rect(color="#EDEDED")
        .encode(  # ty: ignore[missing-attribute]
            y=alt.Y("low:Q", scale=y_scale, axis=y_axis),
            y2="high:Q",
            x=alt.value(0),
            x2=alt.value(PLOT_WIDTH),
        )
    )
    target = (
        alt.Chart(pl.DataFrame({"x": [1.0]}))
        .mark_rule(color="#222222", strokeDash=[4, 3])
        .encode(x=alt.X("x:Q", scale=x_scale))  # ty: ignore[missing-attribute]
    )
    dots = (
        alt.Chart(frame)
        .mark_circle(size=70, opacity=1, aria=False)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X(
                "percent:Q",
                scale=x_scale,
                axis=alt.Axis(
                    title="Readings below q01 (% of rows)", grid=True, gridColor="#EAEAEA"
                ),
            ),
            y=alt.Y("row_y:Q", scale=y_scale, axis=y_axis),
            color=alt.Color(
                "arm:N",
                scale=alt.Scale(domain=list(colours), range=list(colours.values())),
                legend=alt.Legend(orient="top", title=None) if legend else None,
            ),
        )
    )
    return alt.layer(stripe, target, dots).properties(
        width=PLOT_WIDTH, height=110, title=panel_title(text=title)
    )


def figure_primary_examples(*, count: int = 3) -> None:
    """Draw example cold-night windows: the served forecast against the T1 adjusted one."""
    import e00762_primary_calib as calib
    import e00762_primary_inputs as inputs
    import e00762_primary_run as prim

    parameters = json.loads((inputs.REPORT_DIR / "parameters_development.json").read_text())
    chosen = [("2026-02", 0), ("2026-02", 1), ("2026-04", 0)][:count]
    for number, (refit, group) in enumerate(chosen, start=1):
        pack = inputs.load_pack(refit=refit)
        pair = next(
            p for p in parameters
            if p["label"] == "walk-forward"
            and p["refit"] == refit
            and p["group"] == prim.GROUP_NAMES[group]
        )  # fmt: skip
        weight = calib.cold_weight(
            temperature_c=pack.forecast_temperature_c, elevation_deg=pack.elevation_deg
        )
        in_group = pack.group == group
        # The series and origin whose first 4 days hold the most forecast-cold rows.
        window = in_group & (pack.lead_days < 4.0) & (weight >= 1.0)
        keys = np.stack([pack.series[window], pack.origin_s[window]], axis=1)
        pairs, counts = np.unique(keys, axis=0, return_counts=True)
        series_id, origin_s = (int(v) for v in pairs[int(np.argmax(counts))])
        rows = (
            in_group
            & (pack.series == series_id)
            & (pack.origin_s == origin_s)
            & (pack.lead_days < 4.0)
        )
        adjusted = calib.apply_t1(
            q=pack.served[rows],
            weight=weight[rows],
            shift=pair["shift_points"],
            factor=pair["factor"],
        )
        served = pack.served[rows]
        hours = (pack.valid_s[rows] - origin_s) / 3600.0
        origin = datetime.fromtimestamp(origin_s, UTC)
        scale = float(pack.scale[rows][0])
        y_all = np.concatenate(
            [served[:, [0, 10]].ravel(), adjusted[:, [0, 10]].ravel(), pack.y[rows]]
        )
        spread = float(y_all.max() - y_all.min())
        y_domain = (float(y_all.min() - 0.05 * spread), float(y_all.max() + 0.05 * spread))
        x_ticks = [24.0 * k for k in range(5)]
        cold_hours = hours[weight[rows] >= 1.0]
        panels = []
        for name, quantiles, colour in (
            ("P0, the served forecast", served, REFERENCE_COLOUR),
            (
                f"T1, shifted {pair['shift_points']:+.2f} points, widened by {pair['factor']:.2f}",
                adjusted,
                ocf_theme.BRAND_ORANGE,
            ),
        ):
            frame = pl.DataFrame(
                {
                    "h": hours, "y": pack.y[rows], "q01": quantiles[:, 0], "q50": quantiles[:, 5],
                    "q99": quantiles[:, 10], "q05": quantiles[:, 1], "q95": quantiles[:, 9],
                }
            )  # fmt: skip
            x = alt.X(
                "h:Q",
                scale=alt.Scale(domain=[0, 96], nice=False),
                axis=alt.Axis(values=x_ticks, title="Hours after the forecast origin", grid=False),
            )
            y_scale = alt.Scale(domain=list(y_domain), nice=False)
            axis = alt.Axis(title="Points of capacity")
            cold = (
                alt.Chart(pl.DataFrame({"h": cold_hours, "h2": cold_hours + 0.5}))
                .mark_rect(color=ocf_theme.DATA_SKY, opacity=0.18)
                .encode(x=alt.X("h:Q", scale=alt.Scale(domain=[0, 96], nice=False)), x2="h2:Q")  # ty: ignore[missing-attribute]
            )
            wide = (
                alt.Chart(frame)
                .mark_area(color=colour, opacity=0.18)
                .encode(x=x, y=alt.Y("q01:Q", scale=y_scale, axis=axis), y2="q99:Q")  # ty: ignore[missing-attribute]
            )
            narrow = (
                alt.Chart(frame)
                .mark_area(color=colour, opacity=0.3)
                .encode(x=x, y=alt.Y("q05:Q", scale=y_scale, axis=axis), y2="q95:Q")  # ty: ignore[missing-attribute]
            )
            median = (
                alt.Chart(frame)
                .mark_line(color=colour, strokeWidth=2)
                .encode(x=x, y=alt.Y("q50:Q", scale=y_scale, axis=axis))  # ty: ignore[missing-attribute]
            )
            readings = (
                alt.Chart(frame)
                .mark_circle(color=READING_COLOUR, size=14, aria=False)
                .encode(x=x, y=alt.Y("y:Q", scale=y_scale, axis=axis))  # ty: ignore[missing-attribute]
            )
            panels.append(
                alt.layer(cold, wide, narrow, median, readings).properties(
                    width=PLOT_WIDTH, height=150, title=panel_title(text=name)
                )
            )
        crps_p0 = float(calib.crps_rows(y=pack.y[rows], q=served)[weight[rows] >= 1.0].mean())
        crps_t1 = float(calib.crps_rows(y=pack.y[rows], q=adjusted)[weight[rows] >= 1.0].mean())
        chart = titled(
            chart=alt.vconcat(*panels, spacing=16),
            title=(
                f"Primary series {series_id}, origin {origin:%Y-%m-%d}: on cold nights T1 moves "
                f"the CRPS from {crps_p0:.2f} to {crps_t1:.2f} points"
            ),
            subtitle=(
                f"{GROUP_LABEL[prim.GROUP_NAMES[group]]}, refit {refit} (capacity {scale:.1f} MW). "
                "First 4 days: median (line), 5 to 95% band (dark) and 1 to 99% band "
                "(light), against the readings (black dots). Blue shading: the half-hours that "
                "T1 treats as cold nights (forecast 2 m temperature at or below 3 degrees Celsius, "
                "sun more than 5 degrees below the horizon). CRPS: mean over those half-hours."
            ),
        )
        save(chart=chart, name=f"primary_cold_night_example_{number}")


# ------------------------------------------------------------------------------ main


def main() -> None:
    """Draw every figure and write the plain-terms table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--refresh", action="store_true", help="recompute the cached forecasts")
    parser.add_argument("--skip-primary", action="store_true")
    args = parser.parse_args()
    DEV_DIR.mkdir(parents=True, exist_ok=True)
    table = gsp_plain_terms()
    if not args.skip_primary:
        table = pl.concat([table, primary_plain_terms()], how="diagonal_relaxed")
    table.write_csv(PLAIN_TERMS_PATH)
    print_plain_terms(table=table)
    print(f"wrote {PLAIN_TERMS_PATH}", flush=True)
    figure_crps_by_lead_band()
    figure_blend_weights()
    figure_u_by_lead_day()
    figure_a1_null()
    figure_smoothness()
    examples = load_examples(refresh=args.refresh)
    figure_a1_weights_and_shift(examples=examples)
    drawn = figure_examples(examples=examples)
    print(json.dumps(drawn, indent=1))
    if not args.skip_primary:
        figure_primary_crps()
        figure_primary_coverage()
        figure_primary_examples()


if __name__ == "__main__":
    main()
