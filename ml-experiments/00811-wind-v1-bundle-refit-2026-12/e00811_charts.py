"""Experiment 811: the charts of the held-out calibration report.

Draws four SVG charts into `docs/ml-experiments/00811-<slug>/` from the held-out block that
`e00811_calibration.py --stage held-out` scored once: how often the readings fall below each of the
13 delivery levels, how often they fall inside the 5-95% band in each lead band, one 7-day example
forecast, and the training and validation loss of one refit.

**The farms carry only an anonymised label, and no axis or title carries a date or a month.**
`E00784_LABEL_SEED` holds the private seed of experiment 784's farm labels. The script reads it from
the environment and never writes or prints it.

    E00784_LABEL_SEED=<private seed> PYTHONPATH=<as in e00811_calibration.py> \
        .venv/bin/python ml-experiments/00811-*/e00811_charts.py
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Final

import altair as alt
import e00811_common as paths
import e00811_report as report
import e00811_scoring as scoring
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl
from studies.pv_dataset import wind_sites

OUT_DIR: Final[Path] = Path(__file__).resolve().parents[2] / "docs" / "ml-experiments" / paths.SLUG
WIDTH_PX: Final[int] = 640
LINE_WIDTH: Final[float] = 2.0
UNWIDENED_NAME: Final[str] = "Unwidened (k = 1)"
WIDENED_NAME: Final[str] = "Widened (k = 1.2)"
ARM_COLOURS: Final[dict[str, str]] = {UNWIDENED_NAME: ocf.DATA_BLUE, WIDENED_NAME: ocf.BRAND_ORANGE}
EXAMPLE_REFIT: Final[str] = "2026-10-01"
"""The refit month of the example forecast; no title, label, or text names it."""
LOSS_REFIT: Final[str] = "2026-03-01"
LOSS_SEED: Final[int] = 105


def load() -> tuple[pl.DataFrame, dict[str, np.ndarray], float]:
    """Return the scored rows, each forecast's (rows, 13) fractions, and the chosen k."""
    scored = paths.DATA_DIR / "scored"
    rows = pl.read_parquet(scored / "rows.parquet")
    forecasts = {name: np.load(scored / f"{name}.npy") for name in ("unwidened", "widened")}
    k = float(json.loads((paths.DATA_DIR / "k_choice.json").read_text())["k"])
    return rows, forecasts, k


def reliability_chart(*, rows: pl.DataFrame, forecasts: dict[str, np.ndarray]) -> alt.TopLevelMixin:
    """Draw the share of readings at or below each delivery level, against the level."""
    actual = np.maximum(rows["actual"].to_numpy(), 0.0)
    records = []
    for name, forecast in (
        (UNWIDENED_NAME, forecasts["unwidened"]),
        (WIDENED_NAME, forecasts["widened"]),
    ):
        for column, level in enumerate(paths.LEVELS):
            records.append(
                {
                    "arm": name,
                    "level": 100 * level,
                    "observed": 100 * float((actual <= forecast[:, column]).mean()),
                }
            )
    frame = pl.DataFrame(records)
    perfect = "Perfect calibration"
    names = [*ARM_COLOURS, perfect]
    legend = alt.Legend(title=None, orient="top", symbolType="stroke", symbolStrokeWidth=3)
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=names, range=[*ARM_COLOURS.values(), ocf.BLACK_1]),
        legend=legend,
    )
    dash = alt.StrokeDash(
        "arm:N", scale=alt.Scale(domain=names, range=[[1, 0], [1, 0], [4, 4]]), legend=legend
    )
    axis = alt.Axis(values=[0, 25, 50, 75, 100])
    x = alt.X(
        "level:Q",
        title="Quantile level (% of readings the forecast says fall at or below it)",
        scale=alt.Scale(domain=[0, 100], nice=False),
        axis=axis,
    )
    y = alt.Y(
        "observed:Q",
        title="Share of readings at or below the level (%)",
        scale=alt.Scale(domain=[0, 100], nice=False),
        axis=axis,
    )
    diagonal = (
        alt.Chart(
            pl.DataFrame(
                {"arm": [perfect, perfect], "level": [0.0, 100.0], "observed": [0.0, 100.0]}
            )
        )
        .mark_line(strokeWidth=1.5, aria=False)
        .encode(x=x, y=y, color=colour, strokeDash=dash)  # ty: ignore[missing-attribute]
    )
    points = (
        alt.Chart(frame)
        .mark_line(strokeWidth=LINE_WIDTH, aria=False)
        .encode(x=x, y=y, color=colour, strokeDash=dash)  # ty: ignore[missing-attribute]
    )
    return alt.layer(diagonal, points).properties(
        width=WIDTH_PX - 90,
        height=300,
        title=alt.TitleParams(
            [
                "Readings at or below each delivery level, over five held-out months",
                "A forecast whose levels are calibrated lies on the dashed diagonal.",
            ],
            anchor="start",
            fontSize=14,
        ),
    )


def band_chart(*, rows: pl.DataFrame, forecasts: dict[str, np.ndarray]) -> alt.TopLevelMixin:
    """Draw the 5-95% coverage in each lead band for the unwidened and the widened network."""
    bands = ["12 to 36 h", "36 to 84 h", "84 to 168 h", "168 to 347.5 h"]
    actual = np.maximum(rows["actual"].to_numpy(), 0.0)
    band = rows["band"].to_numpy()
    records = []
    for name, forecast in (
        (UNWIDENED_NAME, forecasts["unwidened"]),
        (WIDENED_NAME, forecasts["widened"]),
    ):
        inside = (actual >= forecast[:, scoring.Q05]) & (actual <= forecast[:, scoring.Q95])
        records.extend(
            {
                "arm": name,
                "band": bands[b],
                "coverage": 100 * float(inside[band == b].mean()),
            }
            for b in range(4)
        )
    frame = pl.DataFrame(records)
    names = list(ARM_COLOURS)
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=names, range=[ARM_COLOURS[n] for n in names]),
        legend=alt.Legend(title=None, orient="top"),
    )
    x = alt.X(
        "coverage:Q",
        title="Share of readings inside the 5-95% band (%)",
        scale=alt.Scale(domain=[85, 100], nice=False),
        axis=alt.Axis(values=[85, 88, 90, 93, 95, 100]),
    )
    y = alt.Y("band:N", title="Lead from the 00 UTC run", sort=bands)
    target = (
        alt.Chart(pl.DataFrame({"coverage": [90.0]}))
        .mark_rule(color=ocf.BLACK_1, strokeDash=[4, 4], strokeWidth=1.5, aria=False)
        .encode(x=x)  # ty: ignore[missing-attribute]
    )
    rule_label = (
        alt.Chart(pl.DataFrame({"coverage": [90.0], "text": ["90%: calibrated band"]}))
        .mark_text(align="left", dx=4, dy=-100, color=ocf.BLACK_1, fontSize=11, aria=False)
        .encode(x=x, text="text:N")  # ty: ignore[missing-attribute]
    )
    dots = (
        alt.Chart(frame)
        .mark_point(filled=True, size=120, opacity=1.0, aria=False)
        .encode(x=x, y=y, color=colour, yOffset=alt.YOffset("arm:N"))  # ty: ignore[missing-attribute]
    )
    return alt.layer(target, rule_label, dots).properties(
        width=WIDTH_PX - 140,
        height=220,
        title=alt.TitleParams(
            [
                "Coverage of the 5-95% band by lead band, over five held-out months",
                "Dashed line: the 90% a calibrated band holds.",
            ],
            anchor="start",
            fontSize=14,
        ),
    )


def example_chart(*, rows: pl.DataFrame, forecasts: dict[str, np.ndarray]) -> alt.TopLevelMixin:
    """Draw one farm's 7-day forecast from one run: median, 5-95% band, and reading, by day."""
    sites = wind_sites().sort("site")
    labels = report.farm_labels(sites_frame=sites)
    site = sites["site"][1]
    frame = rows.with_row_index("i").filter(
        (pl.col("site") == site)
        & (pl.col("month") == EXAMPLE_REFIT[:7])
        & (pl.col("lead_run_hours") <= 12 + 7 * 24)
    )
    run_start = (pl.col("valid_time") - pl.duration(hours=pl.col("lead_run_hours"))).alias("run")
    first_run = frame.select(run_start)["run"].min()
    frame = frame.filter(run_start == first_run)
    fcst = forecasts["widened"][frame["i"].to_numpy()]
    day = (frame["lead_run_hours"].to_numpy() - 12.0) / 24.0 + 1.0
    data = pl.DataFrame(
        {
            "day": day,
            "q05": 100 * fcst[:, scoring.Q05],
            "q50": 100 * fcst[:, paths.LEVELS.index(0.5)],
            "q95": 100 * fcst[:, scoring.Q95],
            "reading": 100 * frame["actual"].to_numpy(),
        }
    )
    x = alt.X(
        "day:Q",
        title="Day of the forecast (1 to 7; all times UTC)",
        scale=alt.Scale(domain=[1, 8], nice=False),
        axis=alt.Axis(
            values=[1, 2, 3, 4, 5, 6, 7, 8], labelExpr="datum.value < 8 ? datum.value : ''"
        ),
    )
    y = alt.Y("q50:Q", title="Output (% of capacity)", scale=alt.Scale(domain=[0, 105], nice=False))
    band_name = "5-95% band"
    line_kinds = ["Median forecast", "Reading"]
    line_colours = [ocf.DATA_BLUE, ocf.BLACK_1]
    colour = alt.Color(
        "kind:N",
        scale=alt.Scale(domain=line_kinds, range=line_colours),
        legend=alt.Legend(title=None, orient="top", symbolType="stroke", symbolStrokeWidth=3),
    )
    fill = alt.Fill(
        "kind:N",
        scale=alt.Scale(domain=[band_name], range=[ocf.DATA_BLUE_LIGHT]),
        legend=alt.Legend(title=None, orient="top", symbolType="square", symbolOpacity=0.6),
    )
    band = (
        alt.Chart(data.with_columns(kind=pl.lit(band_name)))
        .mark_area(opacity=0.6, aria=False)
        .encode(x=x, y=alt.Y("q05:Q"), y2="q95:Q", fill=fill)  # ty: ignore[missing-attribute]
    )
    median = (
        alt.Chart(data.with_columns(kind=pl.lit("Median forecast")))
        .mark_line(strokeWidth=LINE_WIDTH, aria=False)
        .encode(x=x, y=y, color=colour)  # ty: ignore[missing-attribute]
    )
    reading = (
        alt.Chart(data.with_columns(kind=pl.lit("Reading")))
        .mark_line(strokeWidth=1.5, aria=False)
        .encode(x=x, y=alt.Y("reading:Q"), color=colour)  # ty: ignore[missing-attribute]
    )
    return alt.layer(band, median, reading).properties(
        width=WIDTH_PX - 90,
        height=260,
        title=alt.TitleParams(
            [
                f"A 7-day forecast of farm {labels[site]} from one run in a held-out month",
                "Widened network (k = 1.2). Output is a share of the farm's capacity scale.",
            ],
            anchor="start",
            fontSize=14,
        ),
    )


def loss_chart() -> alt.TopLevelMixin:
    """Draw the training and validation loss of one refit and seed against the epoch."""
    history = json.loads(
        (paths.fit_dir(arm="WS") / f"refit={LOSS_REFIT}_seed={LOSS_SEED}.json").read_text()
    )
    kinds = ["Training loss", "Validation loss"]
    records = [
        {"epoch": epoch, "kind": kind, "loss": value}
        for kind, key in zip(kinds, ("train", "stop"), strict=True)
        for epoch, value in enumerate(history[key], start=1)
    ]
    best = int(history["best_epoch"])
    frame = pl.DataFrame(records)
    x = alt.X(
        "epoch:Q",
        title="Epoch",
        scale=alt.Scale(domain=[0, len(history["train"]) + 1], nice=False),
        axis=alt.Axis(values=[1, 10, 20, 30, 40]),
    )
    y = alt.Y(
        "loss:Q",
        title="Mixture negative log-likelihood (lower is better)",
        scale=alt.Scale(zero=False),
    )
    stored = "Stored epoch"
    series = [*kinds, stored]
    legend = alt.Legend(title=None, orient="top", symbolStrokeWidth=3, symbolSize=160)
    dash = alt.StrokeDash(
        "series:N", scale=alt.Scale(domain=series, range=[[1, 0], [6, 3], [1, 0]]), legend=legend
    )
    colour = alt.Color(
        "series:N",
        scale=alt.Scale(domain=series, range=[ocf.DATA_BLUE, ocf.DATA_BLUE, ocf.BRAND_ORANGE]),
        legend=legend,
    )
    shape = alt.Shape(
        "series:N",
        scale=alt.Scale(domain=series, range=["stroke", "stroke", "diamond"]),
        legend=legend,
    )
    lines = (
        alt.Chart(frame.with_columns(series=pl.col("kind")))
        .mark_line(strokeWidth=LINE_WIDTH, aria=False)
        .encode(x=x, y=y, strokeDash=dash, color=colour, shape=shape)  # ty: ignore[missing-attribute]
    )
    marker = (
        alt.Chart(
            frame.filter(
                (pl.col("kind") == "Validation loss") & (pl.col("epoch") == best)
            ).with_columns(series=pl.lit(stored))
        )
        .mark_point(filled=True, size=160, opacity=1.0, aria=False)
        .encode(x=x, y=y, strokeDash=dash, color=colour, shape=shape)  # ty: ignore[missing-attribute]
    )
    return alt.layer(lines, marker).properties(
        width=WIDTH_PX - 90,
        height=260,
        title=alt.TitleParams(
            [
                "Loss of one refit and one seed, by epoch",
                ("Solid: training loss. Dashed: validation loss on the held-out weeks."),
            ],
            anchor="start",
            fontSize=14,
        ),
    )


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write a chart as SVG and optimise it with svgo."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
        capture_output=True,
    )


def main() -> int:
    """Draw and save the four charts."""
    rows, forecasts, k = load()
    if k != 1.2:
        msg = f"the chart names say k = 1.2, but k_choice.json holds {k}"
        raise AssertionError(msg)
    save(chart=reliability_chart(rows=rows, forecasts=forecasts), name="reliability")
    save(chart=band_chart(rows=rows, forecasts=forecasts), name="coverage_by_lead_band")
    save(chart=example_chart(rows=rows, forecasts=forecasts), name="example_forecast")
    save(chart=loss_chart(), name="loss_curves")
    return 0


if __name__ == "__main__":
    sys.exit(main())
