"""Draw experiment 797's figures from `scores/facts_dev.json`, the rho table, and the fits.

The charts follow the repository's `dataviz` skill: main OCF data colours, colour first, the
text-column width, every mark in a legend, and SVG through `svgo`. Every number is a mean over the
six metered solar farms in points of the stored effective capacity (positive when the median is
too high). No farm is named, and no calendar date is drawn on a generator series: origin months
carry "year 1" or "year 2", and the example forecasts count days from the run.

1. **rho by run month** for lead-day bands 1, 4, 7, and 14 (a pooled ratio over six farms).
2. **Error by origin month** for E0C, E0, A2, and E0B, with 95% intervals.
3. **Reliability**: the share of observations at or below each quantile, per arm, over Y.
4. **Example forecasts**: the median and the 5% to 95% band of E0C, E0, and A2 against observed
   power, for one anonymised farm and one run in each autumn and in November.
5. **Training and validation loss** of one fit of E0C and of E0.

    PYTHONPATH=<folders of experiments 666 to 797> .venv/bin/python post/e00797_charts.py
"""

import json
import secrets
import subprocess
from pathlib import Path
from typing import Any, Final

import altair as alt
import e00666_common as common
import e00775_charts as e775
import e00788_decompose as e788
import e00795_common as p795
import e00797_common as paths
import plotting.ocf_theme as ocf
import polars as pl

from studies import charts

OUT: Final[Path] = paths.CODE_DIR.parents[1] / "docs" / "ml-experiments" / paths.SLUG
WIDTH: Final[int] = charts.CONTENT_WIDTH_PX
PLOT_WIDTH: Final[int] = WIDTH - 120
ARM_NAMES: Final[dict[str, str]] = {
    "E0C": "E0C: trained and fed on rescaled ENS",
    "E0": "E0: trained and fed on ENS",
    "A2": "A2: trained on CAMS and ERA5, fed ENS",
    "E0B": "E0B: E0 with a trailing 28-day correction",
}
ARM_COLOURS: Final[dict[str, str]] = {
    "E0C": ocf.BRAND_ORANGE,
    "E0": ocf.DATA_BLUE,
    "A2": ocf.DATA_PURPLE,
    "E0B": ocf.DATA_SKY,
}
BAND_COLOURS: Final[dict[int, str]] = {
    1: ocf.DATA_BLUE,
    4: ocf.BRAND_ORANGE,
    7: ocf.DATA_PURPLE,
    14: ocf.DATA_SKY,
}
ZERO_RULE: Final[dict[str, object]] = {"color": "#333333", "strokeWidth": 1}
ZERO_DASH: Final[list[int]] = [4, 3]
TRUTH_COLOUR: Final[str] = "#333333"
MAX_DRAWS: Final[int] = 200
MIN_OBSERVED_SHARE: Final[float] = 0.95
EXAMPLE_REFITS: Final[dict[str, str]] = {
    "First autumn (year 1)": "2025-10-01",
    "Second autumn (year 2)": "2026-10-01",
    "November 2026 (confirmatory month)": "2026-11-01",
}
"""The refit whose runs each example panel is drawn from; the run and the farm are unseeded."""
QUANTILE_LEVELS: Final[dict[str, float]] = {q: int(q[1:]) / 100.0 for q in common.QUANTILES}
HORIZON_DAYS: Final[int] = 14
KEY_DASH: Final[tuple[int, ...]] = tuple(ZERO_DASH)
BAND_OPACITY: Final[float] = 0.15
LOSS_BEST_OPACITY: Final[float] = 0.6


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write the chart as SVG next to the write-up and optimise it with svgo."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
        capture_output=True,
    )


def short_month(*, month: str) -> str:
    """Return `Sep Y1` for `2025-09`, counting the first origin year as year 1."""
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    year = int(month[:4])
    month_number = int(month[5:7])
    cycle = 1 if (year, month_number) < (2026, 9) else 2
    return f"{names[month_number - 1]} Y{cycle}"


def with_key(*, body: alt.LayerChart, key: alt.LayerChart) -> alt.TopLevelMixin:
    """Stack the key of marks above the plot and strip the view border."""
    stacked = alt.vconcat(key.properties(width=PLOT_WIDTH), body, spacing=4)
    return stacked.configure_view(stroke=None)  # ty: ignore[invalid-explicit-return]  # upstream ty bug astral-sh/ty#2520


def zero_rule(*, orient: str = "y") -> alt.Chart:
    """Return the dashed zero reference rule."""
    return (
        alt.Chart(pl.DataFrame({"v": [0.0]}))
        .mark_rule(aria=False, **ZERO_RULE, strokeDash=ZERO_DASH)  # ty: ignore[invalid-argument-type]
        .encode(**{orient: "v:Q"})  # ty: ignore[missing-attribute]
    )


def figure_rho() -> alt.TopLevelMixin:
    """Draw the monthly mean of rho for lead-day bands 1, 4, 7, and 14."""
    rho = (
        pl.read_parquet(paths.RHO_PATH)
        .filter((pl.col("rows") >= paths.RHO_MIN_ROWS) & pl.col("band").is_in(list(BAND_COLOURS)))
        .with_columns(month=pl.col("init_time").dt.strftime("%Y-%m"))
        .group_by("month", "band")
        .agg(pl.col("rho").mean())
        .sort("month", "band")
        .with_columns(band_label=pl.format("Lead day {}", pl.col("band")))
    )
    order = rho["month"].unique(maintain_order=True).to_list()
    colour = alt.Color(
        "band_label:N",
        scale=alt.Scale(
            domain=[f"Lead day {b}" for b in BAND_COLOURS], range=list(BAND_COLOURS.values())
        ),
        legend=alt.Legend(title="Colour: lead day", orient="top"),
    )
    lines = (
        alt.Chart(rho)
        .mark_line(aria=False, point=True)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("month:N", sort=order, title="Month of the run", axis=alt.Axis(labelAngle=-60)),
            y=alt.Y("rho:Q", title="rho (CAMS irradiance over ENS irradiance)"),
            color=colour,
        )
    )
    one = alt.Chart(pl.DataFrame({"v": [1.0]})).mark_rule(
        aria=False, color="#333333", strokeDash=ZERO_DASH
    )
    key = e775.key_row(
        rows=[
            [
                e775.Glyph(kind="dotline", label="Monthly mean of rho", colour=ocf.DATA_BLUE),
                e775.Glyph(
                    kind="line",
                    label="rho = 1: no rescaling",
                    colour=TRUTH_COLOUR,
                    dash=KEY_DASH,
                    stroke=1,
                ),
            ]
        ]
    )
    body = (
        (lines + one.encode(y="v:Q"))  # ty: ignore[missing-attribute]
        .properties(
            width=PLOT_WIDTH,
            height=240,
            title=alt.TitleParams(
                "rho by month of the run, four lead days",
                subtitle=[
                    "Ratio pooled over the six farms' daylight half-hours, 30 to 2 days before the",
                    "run. Dashed line: rho = 1, no rescaling.",
                ],
            ),
        )
    )
    return with_key(body=body, key=key)


def arm_colour(*, title: str, arms: list[str]) -> alt.Color:
    """Return the colour encoding of the named arms, with its legend above the plot."""
    return alt.Color(
        "arm:N",
        scale=alt.Scale(domain=[ARM_NAMES[a] for a in arms], range=[ARM_COLOURS[a] for a in arms]),
        legend=alt.Legend(title=title, orient="top", titleLimit=500, labelLimit=400, columns=2),
    )


def figure_error_by_month(*, facts: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw the error of the median by origin month for four arms."""
    arms = list(ARM_NAMES)
    rows = [
        {
            "order": order,
            "month": short_month(month=month),
            "arm": ARM_NAMES[arm],
            "error": value["E"],
            "low": value["interval_E"][0],
            "high": value["interval_E"][1],
        }
        for arm in arms
        for order, (month, value) in enumerate(facts["per_month"][arm].items())
    ]
    data = pl.DataFrame(rows)
    order = data.filter(pl.col("arm") == ARM_NAMES["E0"])["month"].to_list()
    colour = arm_colour(title="Colour: arm", arms=arms)
    x = alt.X("month:N", sort=order, title="Origin month", axis=alt.Axis(labelAngle=-45))
    bars = (
        alt.Chart(data)
        .mark_rule(aria=False, strokeWidth=2)
        .encode(x=x, y="low:Q", y2="high:Q", color=colour, xOffset="arm:N")  # ty: ignore[missing-attribute]
    )
    dots = (
        alt.Chart(data)
        .mark_point(aria=False, filled=True, size=36)
        .encode(  # ty: ignore[missing-attribute]
            x=x,
            y=alt.Y("error:Q", title="Error of the median (points of capacity; positive is high)"),
            color=colour,
            xOffset="arm:N",
        )
    )
    key = e775.key_row(
        rows=[
            [
                e775.Glyph(kind="dot", label="Mean error", colour=TRUTH_COLOUR, size=36),
                e775.Glyph(kind="vline", label="95% interval", colour=TRUTH_COLOUR),
                e775.Glyph(
                    kind="line", label="Zero error", colour=TRUTH_COLOUR, dash=KEY_DASH, stroke=1
                ),
            ]
        ]
    )
    body = (bars + dots + zero_rule()).properties(
        width=PLOT_WIDTH,
        height=280,
        title=alt.TitleParams(
            "Error of the solar median by origin month, four arms",
            subtitle=[
                "Daylight half-hours at the six metered solar farms, all leads. Dashed line:",
                "zero error. Y1 and Y2 are the first and second year of origins.",
            ],
        ),
    )
    return with_key(body=body, key=key)


def figure_reliability(*, facts: dict[str, Any]) -> alt.TopLevelMixin:
    """Draw the share of observations at or below each quantile, per arm, over Y."""
    arms = ["E0C", "E0", "A2"]
    rows = [
        {"arm": ARM_NAMES[arm], "nominal": QUANTILE_LEVELS[q], "observed": share}
        for arm in arms
        for q, share in facts["reliability_Y"][arm].items()
    ]
    data = pl.DataFrame(rows)
    colour = arm_colour(title="Colour: arm", arms=arms)
    lines = (
        alt.Chart(data)
        .mark_line(aria=False, point=True)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X(
                "nominal:Q", title="Quantile level (nominal share)", scale=alt.Scale(domain=[0, 1])
            ),
            y=alt.Y("observed:Q", title="Observed share", scale=alt.Scale(domain=[0, 1])),
            color=colour,
        )
    )
    diagonal = (
        alt.Chart(pl.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]}))
        .mark_line(aria=False, color="#333333", strokeDash=ZERO_DASH)
        .encode(x="x:Q", y="y:Q")  # ty: ignore[missing-attribute]
    )
    key = e775.key_row(
        rows=[
            [
                e775.Glyph(
                    kind="dotline",
                    label="Observed share at or below each quantile",
                    colour=TRUTH_COLOUR,
                ),
                e775.Glyph(
                    kind="line",
                    label="Perfect calibration",
                    colour=TRUTH_COLOUR,
                    dash=KEY_DASH,
                    stroke=1,
                ),
            ]
        ]
    )
    body = (lines + diagonal).properties(
        width=PLOT_WIDTH,
        height=300,
        title=alt.TitleParams(
            "Reliability of the solar quantiles over the 14 scored months",
            subtitle=[
                "Daylight half-hours at the six farms. Dashed diagonal: a perfectly calibrated",
                "forecast. Below the diagonal, observations are too high for the quantile.",
            ],
        ),
    )
    return with_key(body=body, key=key)


def example_rows(*, root: Path, refit: str, used: set[str]) -> pl.DataFrame:
    """Return one run's quantiles for E0C, E0, and A2 at one farm, with the observed power.

    The farm and the run are drawn without a seed and never printed or stored, so the example
    cannot be traced to a farm or a day. The returned frame holds no timestamp. The drawn farm is
    added to `used`, and a farm in `used` is never drawn again, so no two panels share a farm.
    """
    frames = []
    for family, folder in (("E0C", root), ("E0", p795.REAL_DIR), ("A2", p795.REAL_DIR)):
        table = pl.read_parquet(folder / "fits" / family / f"refit={refit}_seed=310.parquet")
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
    farms = sorted(set(both["series"].unique().to_list()) - used)
    runs = sorted(both["init_time"].unique().to_list())
    for _ in range(MAX_DRAWS):
        farm, init = secrets.choice(farms), secrets.choice(runs)
        run = both.filter((pl.col("series") == farm) & (pl.col("init_time") == init))
        joined = run.join(observed, on=["time", "time_series_id"], how="left")
        if float(joined["actual"].is_not_null().to_numpy().mean()) >= MIN_OBSERVED_SHARE:
            used.add(farm)
            return joined.with_columns(
                hours=(pl.col("time") - pl.col("init_time")).dt.total_minutes() / 60.0
            ).drop("time", "init_time", "series", "time_series_id")
    msg = "no example run with observed power found"
    raise RuntimeError(msg)


def forecast_panel(*, data: pl.DataFrame, title: str) -> alt.Chart:
    """Draw the medians, the 90% bands, and the observed power of one run."""
    arms = ["E0C", "E0", "A2"]
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=arms, range=[ARM_COLOURS[a] for a in arms]),
        legend=None,
    )
    x = alt.X(
        "day:Q",
        scale=alt.Scale(domain=[0.0, float(HORIZON_DAYS)]),
        title="Days after the run (day 0 starts at 00 UTC)",
    )
    band = (
        alt.Chart(data)
        .mark_area(aria=False, opacity=BAND_OPACITY, clip=True)
        .encode(x=x, y="lo:Q", y2="hi:Q", color=colour)  # ty: ignore[missing-attribute]
    )
    median = (
        alt.Chart(data)
        .mark_line(aria=False, strokeWidth=1.3, clip=True)
        .encode(x=x, y=alt.Y("q50p:Q", title="Power (% of capacity)"), color=colour)  # ty: ignore[missing-attribute]
    )
    observed = (
        data.filter(pl.col("arm") == "E0")
        .drop_nulls("actualp")
        .with_columns(q50p=pl.col("actualp"))
    )
    truth = (
        alt.Chart(observed)
        .mark_line(aria=False, strokeWidth=1.2, clip=True)
        .encode(x=x, y="q50p:Q", color=alt.value(TRUTH_COLOUR))  # ty: ignore[missing-attribute]
    )
    return (band + median + truth).properties(width=PLOT_WIDTH, height=170, title=title)


def figure_example(*, root: Path) -> alt.TopLevelMixin:
    """Draw the 14-day horizon of one run at one farm in each autumn and in November."""
    panels = []
    used: set[str] = set()
    for title, refit in EXAMPLE_REFITS.items():
        rows = example_rows(root=root, refit=refit, used=used)
        data = rows.with_columns(
            day=pl.col("hours") / 24.0,
            lo=100.0 * pl.col("q05") / pl.col("new_mw"),
            hi=100.0 * pl.col("q95") / pl.col("new_mw"),
            q50p=100.0 * pl.col("q50") / pl.col("new_mw"),
            actualp=100.0 * pl.col("actual"),
        )
        panels.append(forecast_panel(data=data, title=title))
    arms = ["E0C", "E0", "A2"]
    key = e775.key_row(
        rows=[
            [
                e775.Glyph(kind="line", label=ARM_NAMES[arm], colour=ARM_COLOURS[arm], stroke=2)
                for arm in arms[:2]
            ],
            [
                e775.Glyph(kind="line", label=ARM_NAMES["A2"], colour=ARM_COLOURS["A2"], stroke=2),
                e775.Glyph(kind="line", label="Observed power", colour=TRUTH_COLOUR, stroke=2),
            ],
            [
                e775.Glyph(
                    kind="swatch",
                    label="5% to 95% band, drawn in the arm's colour",
                    colour=TRUTH_COLOUR,
                    opacity=BAND_OPACITY,
                )
            ],
        ]
    )
    return (
        alt.vconcat(key.properties(width=PLOT_WIDTH), *panels)  # ty: ignore[invalid-explicit-return]  # upstream ty bug astral-sh/ty#2520
        .properties(
            title=alt.TitleParams(
                "One run at one farm in each autumn and in November",
                subtitle=[
                    "Each panel draws a different farm and run at random. Colour lines: medians.",
                    "Daylight half-hours only, so each day is a separate arch.",
                ],
            )
        )
        .configure_view(stroke=None)
    )


def figure_loss(*, root: Path) -> alt.TopLevelMixin:
    """Draw the training and validation loss against the epoch of one fit of E0C and of E0."""
    rows = []
    for family, folder in (("E0C", root), ("E0", p795.REAL_DIR)):
        history = json.loads(
            (folder / "fits" / family / "refit=2025-09-01_seed=310.json").read_text()
        )
        for kind, key in (("training", "train"), ("validation", "stop")):
            rows.extend(
                {
                    "epoch": i + 1,
                    "loss": value,
                    "arm": ARM_NAMES[family],
                    "set": kind,
                    "best": history["best_epoch"],
                }
                for i, value in enumerate(history[key])
            )
    data = pl.DataFrame(rows)
    colour = arm_colour(title="Colour: arm", arms=["E0C", "E0"])
    dash = alt.StrokeDash(
        "set:N",
        scale=alt.Scale(domain=["training", "validation"], range=[[1, 0], [5, 4]]),
        legend=alt.Legend(title="Solid: training; dashed: validation", orient="top"),
    )
    lines = (
        alt.Chart(data)
        .mark_line(aria=False)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("epoch:Q", title="Epoch"),
            y=alt.Y(
                "loss:Q",
                title="Negative log-likelihood (lower is better)",
                scale=alt.Scale(zero=False),
            ),
            color=colour,
            strokeDash=dash,
        )
    )
    best = (
        alt.Chart(data.filter(pl.col("set") == "validation").unique(subset=["arm"]))
        .mark_rule(aria=False, strokeWidth=1, opacity=LOSS_BEST_OPACITY)
        .encode(x="best:Q", color=colour)  # ty: ignore[missing-attribute]
    )
    key = e775.key_row(
        rows=[
            [
                e775.Glyph(
                    kind="vline",
                    label="Epoch of the stored network",
                    colour=TRUTH_COLOUR,
                    stroke=1,
                )
            ]
        ]
    )
    body = (lines + best).properties(
        width=PLOT_WIDTH,
        height=240,
        title=alt.TitleParams(
            "Training and validation loss, one fit per arm",
            subtitle=[
                "Refit of the first September origin month, seed 310. The thin vertical line",
                "marks the epoch of the stored network.",
            ],
        ),
    )
    return with_key(body=body, key=key)


def main() -> None:
    """Draw and save the figures."""
    facts = json.loads((paths.SCORE_DIR / "facts_dev.json").read_text())
    save(chart=figure_rho(), name="rho-by-month")
    save(chart=figure_error_by_month(facts=facts), name="error-by-month")
    save(chart=figure_reliability(facts=facts), name="reliability")
    save(chart=figure_example(root=paths.DATA_DIR), name="example-forecast")
    save(chart=figure_loss(root=paths.DATA_DIR), name="training-loss")


if __name__ == "__main__":
    main()
