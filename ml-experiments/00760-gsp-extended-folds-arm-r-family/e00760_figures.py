"""Experiment 760: the write-up's figures, as optimised SVG files (CPU, read only).

Reads `scores/verdict.json`, `scores/sealed/result.json`, `scores/{dev,sealed}/rows/`, the stored
forecasts of arm R and arm RL, and arm R's loss histories, all under the experiment's data folder.
Writes SVG charts and `figures_manifest.json` into
`docs/ml-experiments/00760-gsp-extended-folds-arm-r-family/` (or `--out`), each SVG run through
`npx svgo@4 --multipass --precision=1 --final-newline`:

- `contrasts.svg`: the four counted contrasts with their 98.75% development intervals, and the
  sealed-block point estimates beside them;
- `per_fold_differences.svg`: each arm's CRPS minus arm R's in each of the 25 folds, per series;
- `forecast_examples_series_28.svg` and `forecast_examples_series_27.svg`: arm R's first 48 hours
  and 14 days, and arm RL's 14 days, from one winter and one summer development origin, against the
  cleaned readings;
- `tail_calibration.svg`: pinball loss at q01, q05, q95, and q99, and the share of readings inside
  the 90% band, per arm;
- `loss_histories.svg`: training and validation loss against epoch of arm R's three training
  stages, one fold and one seed, with the epoch of the stored weights marked;
- `crps_against_climatology.svg`: arm R's CRPS in each fold against the month-by-half-hour
  climatology's.

Series 27 and 28 are grid supply points (substations), not generators, so the charts name them and
put calendar dates on the axes. Every plotted number comes from the stored files. The forecast
examples use the typical origin of each season: the development origin day whose 14-day CRPS of arm
R is the median of the season's origins (winter is November to February, summer is May to August),
so no origin is picked for how it looks. The origins chosen on the last run are recorded in
`figures_manifest.json` and printed. On the last run they were, at 09:00 UTC, series 28: winter
2026-02-08 and summer 2025-06-06; series 27: winter 2025-01-25 and summer 2025-05-09. The arms'
forecasts are the 10-seed quantile average, sorted, as in `e00760_score.py`.

The chart colours are not run through the bundled `validate_palette.py`, which is not installed
in this checkout; every arm also has its own point shape or row, so colour is not the only cue.

Usage: python e00760_figures.py [--loss-fold 2025-09] [--loss-seed 0] [--out DIR]
"""

import argparse
import json
import subprocess
import textwrap
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Final, cast

import altair as alt
import e00740_common as k740  # ty: ignore[unresolved-import]
import e00760_common as mine
import e00760_report as report
import numpy as np
import polars as pl
from plotting import ocf_theme  # registers and enables the OCF theme

WIDTH: Final[int] = 680
"""`studies.charts.CONTENT_WIDTH_PX`, the width of the docs text column."""
PLOT_WIDTH: Final[int] = WIDTH - 90
DOCS: Final[Path] = mine.CODE_DIR.parents[1] / "docs" / "ml-experiments" / mine.NAME
SERIES: Final[tuple[int, int]] = (k740.SERIES_28, k740.SERIES_27)
SERIES_LABEL: Final[dict[int, str]] = {
    k740.SERIES_28: "Series 28 (Bicker Fen 132kV, D1; the series that decides the verdict)",
    k740.SERIES_27: "Series 27 (Walpole 132kV, D6; the second series)",
}
SHORT_LABEL: Final[dict[int, str]] = {k740.SERIES_28: "Series 28", k740.SERIES_27: "Series 27"}
GREY: Final[str] = "#6E6E6E"
DARK: Final[str] = "#222222"
MODEL_LABEL: Final[dict[str, str]] = {
    "R": "Arm R (control)",
    "RL": "Arm RL (long ENS history)",
    "RG": "Arm RG (one network per series)",
    "RZ": "Arm RZ (CAMS columns zeroed)",
    "climatology": "Climatology",
    "manual_heuristic": "Manual heuristic",
}
MODEL_COLOUR: Final[dict[str, str]] = {
    "R": ocf_theme.DATA_BLUE,
    "RL": ocf_theme.BRAND_ORANGE,
    "RG": ocf_theme.DATA_GREEN,
    "RZ": ocf_theme.DATA_PURPLE,
    "climatology": GREY,
}
MODEL_SHAPE: Final[dict[str, str]] = {
    "R": "circle",
    "RL": "square",
    "RG": "triangle-up",
    "RZ": "diamond",
    "climatology": "cross",
}
BLOCK_LABEL: Final[dict[str, str]] = {"dev": "Development folds", "sealed": "Sealed folds"}
WINTER: Final[tuple[str, ...]] = ("11", "12", "01", "02")
SUMMER: Final[tuple[str, ...]] = ("05", "06", "07", "08")
LEVELS: Final[tuple[str, ...]] = (
    "q01", "q02", "q05", "q10", "q20", "q35", "q50", "q65", "q80", "q90", "q95", "q98", "q99",
)  # fmt: skip
EXAMPLE_COLUMNS: Final[tuple[str, ...]] = ("q05", "q20", "q50", "q80", "q95")
HORIZON_ROWS: Final[int] = 672
"""The scored window: 14 days of half-hours from 12:00 UTC on the origin day."""
SCORE_START_HOUR: Final[int] = 12
RAW_ORIGIN_HOUR: Final[int] = 9
"""Stored forecasts have the 09:00 UTC origin; the scorer relabels the scored window to 12:00."""
ROW_HEADER: Final[alt.Header] = alt.Header(
    labelOrient="top", labelAngle=0, labelAlign="left", labelFontSize=12, labelPadding=4
)
"""A row facet's label, above its panel, so it never covers the axis labels."""
TITLE_CHARS: Final[int] = 80
TEXT_CHARS: Final[int] = 115
MAX_SVG_BYTES: Final[int] = 500_000


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loss-fold", default=mine.DEV_FOLDS[len(mine.DEV_FOLDS) // 2])
    parser.add_argument("--loss-seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DOCS)
    return parser.parse_args()


def wrap(*, text: str, width: int = TEXT_CHARS) -> list[str]:
    """Return `text` as lines of at most `width` characters, for a Vega-Lite title."""
    return textwrap.wrap(text, width=width, break_long_words=False) or [text]


def titled(*, title: str, subtitle: str) -> alt.Title:
    """Return a title and subtitle wrapped to the plot width."""
    return alt.Title(wrap(text=title, width=TITLE_CHARS), subtitle=wrap(text=subtitle))


def save(*, chart: alt.TopLevelMixin, out: Path, name: str) -> None:
    """Write the chart as SVG, optimise it with svgo, and check its size.

    Args:
        chart: The chart to write.
        out: The folder that receives the SVG file.
        name: The file name without its extension.

    Raises:
        ValueError: If the optimised file is over the 500 KB limit of the repository's hook.
    """
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "--yes", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
        capture_output=True,
    )
    size = path.stat().st_size
    if size > MAX_SVG_BYTES:
        msg = f"{path} is {size:,} bytes, over the 500 KB limit"
        raise ValueError(msg)
    print(f"wrote {path} ({size:,} bytes)", flush=True)


def scores_dir() -> Path:
    """Return the scores folder of the run."""
    return mine.experiment_root() / "scores"


def read_rows(*, columns: list[str]) -> pl.DataFrame:
    """Return the per-row scores of the development and sealed folds, with a `block` column."""
    frames = []
    for block in ("dev", "sealed"):
        folder = scores_dir() / block / "rows"
        scan = pl.scan_parquet(sorted(folder.glob("20??-??.parquet")))
        frames.append(
            scan.filter(pl.col("model") != "observed")
            .select(*columns)
            .with_columns(block=pl.lit(block))
            .collect()
        )
    return pl.concat(frames)


# --- 1. the counted contrasts ---------------------------------------------------------------------


def contrasts(*, verdict: dict[str, Any], sealed: dict[str, Any]) -> tuple[alt.TopLevelMixin, str]:
    """Return the four counted contrasts, development intervals beside sealed points."""
    rows = []
    for name, (a, b, series, _kind) in report.CONTRASTS.items():
        label = f"{name}: {a} minus {b}, series {series}"
        c = verdict["contrasts"][name]
        rows.append(
            {
                "contrast": label, "block": "Development folds", "point": c["point"],
                "lower": c["lower"], "upper": c["upper"],
            }
        )  # fmt: skip
        rows.append(
            {
                "contrast": label, "block": "Sealed folds", "point": sealed["points"][name],
                "lower": None, "upper": None,
            }
        )  # fmt: skip
    data = pl.DataFrame(rows, schema_overrides={"lower": pl.Float64, "upper": pl.Float64})
    order = data["contrast"].unique(maintain_order=True).to_list()
    excluded = verdict["contrasts"]
    n_excl = sum(1 for c in excluded.values() if c["upper"] < 0 or c["lower"] > 0)
    flipped = sum(
        1
        for name in excluded
        if np.sign(excluded[name]["point"]) != np.sign(sealed["points"][name])
    )
    lead = "None of the" if n_excl == 0 else f"{n_excl} of the"
    title = (
        f"{lead} 4 counted contrasts has a development interval that excludes zero, and "
        f"{flipped} of the 4 change sign in the sealed folds"
    )
    subtitle = (
        "Difference in CRPS between an arm and arm R (points of capacity; more negative is better "
        "than arm R). Filled dot and line: development point and 98.75% interval. Hollow dot: "
        "sealed point, no interval."
    )
    colour = alt.Color(
        "block:N",
        scale=alt.Scale(
            domain=["Development folds", "Sealed folds"],
            range=[ocf_theme.DATA_BLUE, ocf_theme.BRAND_ORANGE],
        ),
        legend=alt.Legend(orient="top", title=None),
    )
    y = alt.Y("contrast:N", sort=order, title=None, axis=alt.Axis(labelLimit=260, labelFontSize=11))
    x = alt.X(
        "point:Q",
        title="Arm CRPS minus arm R's CRPS (points of capacity; more negative is better)",
    )
    offset = alt.YOffset("block:N", sort=["Development folds", "Sealed folds"])
    rule = (
        alt.Chart(data)  # ty: ignore[unresolved-attribute]
        .mark_rule(strokeWidth=2, aria=False)
        .encode(x="lower:Q", x2="upper:Q", y=y, yOffset=offset, color=colour)
    )
    dev = (
        alt.Chart(data.filter(pl.col("block") == "Development folds"))  # ty: ignore[unresolved-attribute]
        .mark_point(filled=True, size=70, aria=False)
        .encode(x=x, y=y, yOffset=offset, color=colour)
    )
    seal = (
        alt.Chart(data.filter(pl.col("block") == "Sealed folds"))  # ty: ignore[unresolved-attribute]
        .mark_point(filled=False, size=70, strokeWidth=2, aria=False)
        .encode(x=x, y=y, yOffset=offset, color=colour)
    )
    zero = (
        alt.Chart(pl.DataFrame({"zero": [0.0], "label": ["same as arm R"]}))  # ty: ignore[unresolved-attribute]
        .mark_rule(color=DARK, strokeDash=[4, 3], aria=False)
        .encode(x="zero:Q")
    )
    zero_text = (
        alt.Chart(pl.DataFrame({"zero": [0.0], "label": ["same as arm R"]}))  # ty: ignore[unresolved-attribute]
        .mark_text(align="left", dx=4, dy=-4, baseline="bottom", fontSize=11, color=DARK)
        .encode(x="zero:Q", text="label:N", y=alt.value(0))
    )
    chart = (
        alt.layer(zero, rule, dev, seal, zero_text)
        .properties(width=PLOT_WIDTH, height=190)
        .properties(title=titled(title=title, subtitle=subtitle))
    )
    caption = (
        f"{title}. Each contrast is an arm's CRPS minus arm R's (points of capacity, 10-seed "
        "quantile average); the development interval is the 98.75% interval that resamples "
        "whole origin months."
    )
    return chart, caption


# --- 2. per-fold differences ---------------------------------------------------------------------


def per_fold_frame(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return per series, model, and fold: the mean CRPS and the block of the fold."""
    return (
        rows.group_by("time_series_id", "model", "month", "block")
        .agg(crps=pl.col("crps13").mean())
        .sort("time_series_id", "model", "month")
    )


def per_fold_differences(*, fold: pl.DataFrame) -> tuple[alt.TopLevelMixin, str]:
    """Return each arm minus arm R in each fold, per series."""
    base = fold.filter(pl.col("model") == "R").select("time_series_id", "month", r="crps")
    diff = (
        fold.filter(pl.col("model").is_in(["RL", "RG", "RZ"]))
        .join(base, on=["time_series_id", "month"], how="left", validate="m:1")
        .with_columns(difference=pl.col("crps") - pl.col("r"))
        .with_columns(arm=pl.col("model").replace_strict(MODEL_LABEL))
    )
    rl28 = diff.filter(
        pl.col("time_series_id") == k740.SERIES_28,
        pl.col("model") == "RL",
        pl.col("block") == "dev",
    )
    wins = int((rl28["difference"] < 0).sum())
    worst = rl28.sort("difference", descending=True).row(0, named=True)
    arms = [MODEL_LABEL[m] for m in ("RL", "RG", "RZ")]
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=arms, range=[MODEL_COLOUR[m] for m in ("RL", "RG", "RZ")]),
        legend=alt.Legend(orient="top", columns=3, title=None, labelLimit=240),
    )
    x = alt.X(
        "month:N",
        sort=list(mine.FOLDS),
        title="Origin month of the fold (the last 5 are the sealed folds)",
        axis=alt.Axis(labelAngle=-90, labelFontSize=10),
    )
    panels = []
    for series in SERIES:
        sub = diff.filter(pl.col("time_series_id") == series)
        y = alt.Y("difference:Q", title="Arm CRPS minus arm R's (points)")
        offset = alt.XOffset("arm:N", sort=arms)
        dev = (
            alt.Chart(sub.filter(pl.col("block") == "dev"))  # ty: ignore[unresolved-attribute]
            .mark_point(filled=True, size=36, aria=False)
            .encode(x=x, y=y, xOffset=offset, color=colour)
        )
        seal = (
            alt.Chart(sub.filter(pl.col("block") == "sealed"))  # ty: ignore[unresolved-attribute]
            .mark_point(filled=False, size=36, strokeWidth=1.8, aria=False)
            .encode(x=x, y=y, xOffset=offset, color=colour)
        )
        zero = (
            alt.Chart(pl.DataFrame({"zero": [0.0]}))  # ty: ignore[unresolved-attribute]
            .mark_rule(color=DARK, strokeDash=[4, 3], aria=False)
            .encode(y="zero:Q")
        )
        panels.append(
            alt.layer(zero, dev, seal).properties(
                width=PLOT_WIDTH,
                height=170,
                title=alt.TitleParams(SERIES_LABEL[series], fontSize=12, anchor="start"),
            )
        )
    title = (
        f"Arm RL beat arm R in {wins} of {rl28.height} development folds at series 28, and the "
        f"worst fold was {worst['month']} (+{worst['difference']:.2f} points)"
    )
    subtitle = (
        "Mean CRPS of each arm minus arm R's, per fold (points of capacity; below the dashed zero "
        "line is better than arm R). Filled dot: development fold. Hollow dot: sealed fold."
    )
    chart = alt.vconcat(*panels, spacing=14).properties(
        title=titled(title=title, subtitle=subtitle)
    )
    caption = (
        f"{title}. Each dot is one fold's mean CRPS of an arm minus arm R's at one series; "
        "filled dots are development folds and hollow dots are sealed folds."
    )
    return chart, caption


# --- 3. example forecasts ------------------------------------------------------------------------


def typical_origins(*, rows: pl.DataFrame, series: int) -> dict[str, datetime]:
    """Return, per season, the development origin day with the median 14-day CRPS of arm R.

    Args:
        rows: The per-row scores of every fold.
        series: The series.

    Returns:
        The raw (09:00 UTC) origin of the typical winter and summer origin day.
    """
    per_origin = (
        rows.filter(
            pl.col("block") == "dev", pl.col("model") == "R", pl.col("time_series_id") == series
        )
        .group_by("power_fcst_init_time")
        .agg(crps=pl.col("crps13").mean(), n=pl.len())
        .filter(pl.col("n") == HORIZON_ROWS)
        .with_columns(calendar=pl.col("power_fcst_init_time").dt.strftime("%m"))
        .sort("crps", "power_fcst_init_time")
    )
    out = {}
    for season, months in (("Winter", WINTER), ("Summer", SUMMER)):
        sub = per_origin.filter(pl.col("calendar").is_in(months))
        pick = sub.row(sub.height // 2, named=True)["power_fcst_init_time"]
        out[season] = pick.replace(hour=RAW_ORIGIN_HOUR)
    return out


def example_data(
    *, arm: str, series: int, origin: datetime, truth: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return one origin's seed-averaged quantiles and the readings, in points of capacity.

    The scored window starts at 12:00 UTC on the origin day and holds 14 days of half-hours.
    """
    month = origin.strftime("%Y-%m")
    folder = mine.experiment_root() / f"arm_{arm}" / "work" / k740.GROUP / "seed_preds13" / k740.TAG
    start = origin.replace(hour=SCORE_START_HOUR)
    frames = [
        pl.read_parquet(folder / f"{month}_s{seed}.parquet")
        .filter(pl.col("time_series_id") == series, pl.col("power_fcst_init_time") == origin)
        .filter(pl.col("valid_time") >= start)
        .sort("valid_time")
        .head(HORIZON_ROWS)
        for seed in mine.SEEDS
    ]
    stacked = np.stack([f.select(LEVELS).to_numpy().astype(np.float64) for f in frames])
    averaged = np.sort(stacked.mean(axis=0), axis=1) * 100
    forecast = pl.DataFrame({"valid_time": frames[0]["valid_time"]}).with_columns(
        *[pl.Series(c, averaged[:, LEVELS.index(c)]) for c in EXAMPLE_COLUMNS]
    )
    readings = truth.filter(
        pl.col("time_series_id") == series,
        pl.col("valid_time").is_between(forecast["valid_time"].min(), forecast["valid_time"].max()),
    ).select("valid_time", power=pl.col("observed") * 100)
    return forecast, readings


def roughness(*, values: np.ndarray) -> float:
    """Return the mean absolute second difference of a regular series."""
    return float(np.abs(np.diff(values, n=2)).mean())


def example_panel(
    *, data: tuple[pl.DataFrame, pl.DataFrame], days: int, title: str, colour: str
) -> alt.LayerChart:
    """Return one panel of the first `days` days of a forecast against the readings."""
    forecast, readings = data
    end = forecast["valid_time"].min() + timedelta(days=days)  # ty: ignore[unsupported-operator]
    forecast = forecast.filter(pl.col("valid_time") < end)
    readings = readings.filter(pl.col("valid_time") < end)
    axis = (
        alt.Axis(format="%a %H:%M", tickCount=6, labelAngle=0)
        if days <= 2
        else alt.Axis(format="%a %d %b", tickCount={"interval": "day", "step": 2}, labelAngle=0)
    )
    x = alt.X("valid_time:T", title=None, axis=axis)
    band90 = (
        alt.Chart(forecast)  # ty: ignore[unresolved-attribute]
        .mark_area(color=colour, opacity=0.2, aria=False)
        .encode(x=x, y=alt.Y("q05:Q", title="Power (points of capacity)"), y2="q95:Q")
    )
    band60 = (
        alt.Chart(forecast)  # ty: ignore[unresolved-attribute]
        .mark_area(color=colour, opacity=0.35, aria=False)
        .encode(x=x, y="q20:Q", y2="q80:Q")
    )
    median = (
        alt.Chart(forecast)  # ty: ignore[unresolved-attribute]
        .mark_line(color=colour, strokeWidth=1.5, aria=False)
        .encode(x=x, y="q50:Q")
    )
    obs = (
        alt.Chart(readings)  # ty: ignore[unresolved-attribute]
        .mark_line(color=DARK, strokeWidth=1, aria=False)
        .encode(x=x, y="power:Q")
    )
    layered = alt.layer(band90, band60, median, obs).properties(
        width=PLOT_WIDTH, height=110, title=alt.TitleParams(title, fontSize=12, anchor="start")
    )
    return cast("alt.LayerChart", layered)  # `properties` is typed as returning a union


def forecast_examples(
    *, series: int, origins: dict[str, datetime], truth: pl.DataFrame
) -> tuple[alt.TopLevelMixin, str, dict[str, str]]:
    """Return, per season, arm R's first 48 hours and 14 days and arm RL's 14 days."""
    panels = []
    notes = []
    for season, origin in origins.items():
        stamp = origin.strftime("%d %B %Y")
        for arm, days, text in (
            ("R", 2, "first 48 hours"),
            ("R", 14, "all 14 days"),
            ("RL", 14, "all 14 days"),
        ):
            data = example_data(arm=arm, series=series, origin=origin, truth=truth)
            panels.append(
                example_panel(
                    data=data, days=days, colour=MODEL_COLOUR[arm],
                    title=f"{season}, {MODEL_LABEL[arm]}: {text} from 12:00 UTC on {stamp}",
                )
            )  # fmt: skip
            if days == 14:
                joined = data[0].join(data[1], on="valid_time", how="inner")
                ratio = roughness(values=joined["q50"].to_numpy()) / roughness(
                    values=joined["power"].to_numpy()
                )
                notes.append((season, arm, ratio))
    jagged = [f"{s} {a}" for s, a, r in notes if r > 1]
    smooth_text = (
        "The median looks jagged (rougher than the readings) in: " + ", ".join(jagged) + "."
        if jagged
        else "No plotted median is rougher than the readings."
    )
    ratios = "; ".join(f"{s} {a} {r:.2f}" for s, a, r in notes)
    title = f"{SERIES_LABEL[series]}: forecasts from a typical winter and summer origin"
    subtitle = (
        "Dark line: cleaned readings. Coloured line: median of the 10-seed average. Dark band: "
        "20% to 80% quantiles (a 60% band). Light band: 5% to 95% quantiles (a 90% band). "
        "Median's roughness as a fraction of the readings' roughness (mean absolute second "
        f"difference over 14 days): {ratios}."
    )
    chart = alt.vconcat(*panels, spacing=14).properties(
        title=titled(title=title, subtitle=subtitle)
    )
    caption = (
        f"{title}. Origins are the development origin days with the median 14-day CRPS of arm "
        f"R in each season: {', '.join(f'{k} {v:%Y-%m-%d}' for k, v in origins.items())}. "
        f"{smooth_text} Roughness ratios of the median to the readings: {ratios}."
    )
    chosen = {k: f"{v:%Y-%m-%d} 09:00 UTC" for k, v in origins.items()}
    return chart, caption, chosen


# --- 4. tails and coverage -----------------------------------------------------------------------


def tail_calibration(*, rows: pl.DataFrame) -> tuple[alt.TopLevelMixin, str]:
    """Return the pinball loss at the four tail levels and the in-90%-band share per arm."""
    dev = rows.filter(pl.col("block") == "dev")
    means = dev.group_by("time_series_id", "model").agg(
        pinball_q01=pl.col("pinball_q01").mean(),
        pinball_q05=pl.col("pinball_q05").mean(),
        pinball_q95=pl.col("pinball_q95").mean(),
        pinball_q99=pl.col("pinball_q99").mean(),
        in90=pl.col("in90").mean() * 100,
    )
    models = ["R", "RL", "RG", "RZ", "climatology"]
    labels = [MODEL_LABEL[m] for m in models]
    means = means.with_columns(arm=pl.col("model").replace_strict(MODEL_LABEL)).with_columns(
        series=pl.col("time_series_id").replace_strict(SHORT_LABEL)
    )
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=labels, range=[MODEL_COLOUR[m] for m in models]),
        legend=alt.Legend(orient="top", columns=3, title=None, labelLimit=240),
    )
    shape = alt.Shape(
        "arm:N", scale=alt.Scale(domain=labels, range=[MODEL_SHAPE[m] for m in models]), legend=None
    )
    long = means.unpivot(
        on=["pinball_q01", "pinball_q05", "pinball_q95", "pinball_q99"],
        index=["series", "arm"],
        variable_name="level",
        value_name="loss",
    ).with_columns(
        level=pl.col("level").str.replace("pinball_", "Pinball loss at "),
    )
    levels = [f"Pinball loss at {q}" for q in ("q01", "q05", "q95", "q99")]
    pinball = (
        alt.Chart(long)  # ty: ignore[unresolved-attribute]
        .mark_point(filled=True, size=60, aria=False)
        .encode(
            x=alt.X(
                "loss:Q",
                title=None,
                scale=alt.Scale(zero=False, nice=False, padding=12),
                axis=alt.Axis(tickCount=3),
            ),
            y=alt.Y("arm:N", sort=labels, axis=None),
            color=colour,
            shape=shape,
        )
        .properties(width=PLOT_WIDTH // 4 - 12, height=70)
        .facet(
            column=alt.Column(
                "level:N", sort=levels, title=None, header=alt.Header(labelFontSize=11)
            ),
            row=alt.Row("series:N", title=None, sort=list(SHORT_LABEL.values()), header=ROW_HEADER),
        )
        .resolve_scale(x="independent")
    )
    cover_points = (
        alt.Chart()  # ty: ignore[unresolved-attribute]
        .mark_point(filled=True, size=60, aria=False)
        .encode(
            x=alt.X(
                "in90:Q",
                title="Share of readings between q05 and q95 (%; dashed line = 90, calibrated)",
                scale=alt.Scale(domain=[83, 91]),
            ),
            y=alt.Y("arm:N", sort=labels, axis=None),
            color=colour,
            shape=shape,
        )
        .properties(width=PLOT_WIDTH // 2 - 30, height=70)
    )
    cover_rule = (
        alt.Chart()  # ty: ignore[unresolved-attribute]
        .mark_rule(strokeDash=[4, 3], color=GREY, aria=False)
        .transform_calculate(calibrated="90")
        .encode(x=alt.X("calibrated:Q", scale=alt.Scale(domain=[83, 91])))
    )
    cover = (
        alt.layer(cover_points, cover_rule, data=means)
        .facet(
            column=alt.Column(
                "series:N",
                sort=list(SHORT_LABEL.values()),
                title=None,
                header=alt.Header(labelFontSize=11),
            ),
        )
        .resolve_scale(x="independent")
    )
    r28 = means.filter(pl.col("model") == "R", pl.col("time_series_id") == k740.SERIES_28).row(
        0, named=True
    )
    r27 = means.filter(pl.col("model") == "R", pl.col("time_series_id") == k740.SERIES_27).row(
        0, named=True
    )
    title = (
        f"Arm R's 90% band holds {r28['in90']:.1f}% of readings at series 28 and "
        f"{r27['in90']:.1f}% at series 27 (development folds)"
    )
    subtitle = (
        "Top: mean pinball loss at the four tail levels (points of capacity; smaller is better), "
        "per arm, development rows. Bottom: share of readings between the 5% and 95% quantiles "
        "(a calibrated forecast scores 90)."
    )
    chart = alt.vconcat(pinball, cover, spacing=16).properties(
        title=titled(title=title, subtitle=subtitle)
    )
    caption = (
        f"{title}. Each dot is one arm's mean over all development rows at one series; "
        "the top panels have an independent x axis per level."
    )
    return chart, caption


# --- 5. loss histories ---------------------------------------------------------------------------

STAGES: Final[tuple[tuple[str, str], ...]] = (
    ("pretrain", "Stage 1 (pre-training)"),
    ("step2", "Stage 2"),
    ("finetune", "Stage 3 (fine-tuning)"),
)


def loss_histories(*, fold: str, seed: int) -> tuple[alt.TopLevelMixin, str]:
    """Return arm R's training and validation loss, one fold and seed, per training stage."""
    folder = mine.arm_root(arm="R") / "work" / k740.GROUP / "loss_history"
    panels = []
    notes = []
    for stage_number, (stage, label) in enumerate(STAGES, start=1):
        body = json.loads((folder / stage / f"{fold}_s{seed}.json").read_text())
        rows = [
            {"epoch": e["epoch"], "loss": e[key], "kind": kind}
            for e in body["epochs"]
            for kind, key in (("Training", "train"), ("Validation", "val"))
        ]
        best = next(e for e in body["epochs"] if e["epoch"] == body["best_epoch"])
        stored = pl.DataFrame(
            [{"epoch": body["best_epoch"], "loss": best["val"], "kind": "Validation"}]
        )
        notes.append(f"epoch {body['best_epoch']} of {len(rows) // 2} in stage {stage_number}")
        colour = alt.Color(
            "kind:N",
            scale=alt.Scale(
                domain=["Training", "Validation"],
                range=[ocf_theme.DATA_BLUE, ocf_theme.BRAND_ORANGE],
            ),
            title=None,
            legend=alt.Legend(orient="top"),
        )
        x = alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1, format="d"))
        y = alt.Y("loss:Q", title="Negative log-likelihood", scale=alt.Scale(zero=False))
        lines = (
            alt.Chart(pl.DataFrame(rows))  # ty: ignore[unresolved-attribute]
            .mark_line(strokeWidth=1.5, aria=False)
            .encode(x=x, y=y, color=colour)
        )
        dot = (
            alt.Chart(stored)  # ty: ignore[unresolved-attribute]
            .mark_point(filled=True, size=90, shape="diamond", aria=False)
            .encode(x=x, y=y, color=colour)
        )
        panels.append(
            alt.layer(lines, dot).properties(
                width=PLOT_WIDTH,
                height=130,
                title=alt.TitleParams(label, fontSize=12, anchor="start"),
            )
        )
    title = f"Arm R stores {', '.join(notes)} (fold {fold}, seed {seed})"
    subtitle = (
        "Training and validation loss against epoch, arm R, fold and seed as in the title. "
        "Diamond: the epoch whose weights are stored. Training loss is averaged over batches with "
        "dropout on; validation loss is on the held-out weeks."
    )
    chart = alt.vconcat(*panels, spacing=14).properties(
        title=titled(title=title, subtitle=subtitle)
    )
    caption = (
        f"{title}. One panel per training stage; x is the epoch and y is the loss "
        "(negative log-likelihood); the diamond marks the stored epoch."
    )
    return chart, caption


# --- 6. CRPS against climatology -----------------------------------------------------------------


def against_climatology(*, fold: pl.DataFrame) -> tuple[alt.TopLevelMixin, str]:
    """Return arm R's CRPS per fold beside the climatology's, per series."""
    sub = fold.filter(pl.col("model").is_in(["R", "climatology"])).with_columns(
        arm=pl.col("model").replace_strict(MODEL_LABEL)
    )
    labels = [MODEL_LABEL["R"], MODEL_LABEL["climatology"]]
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=labels, range=[MODEL_COLOUR["R"], MODEL_COLOUR["climatology"]]),
        legend=alt.Legend(orient="top", title=None),
    )
    x = alt.X(
        "month:N",
        sort=list(mine.FOLDS),
        title="Origin month of the fold (the last 5 are the sealed folds)",
        axis=alt.Axis(labelAngle=-90, labelFontSize=10),
    )
    panels = []
    for series in SERIES:
        data = sub.filter(pl.col("time_series_id") == series)
        y = alt.Y("crps:Q", title="CRPS (points of capacity)", scale=alt.Scale(zero=False))
        lines = (
            alt.Chart(data)  # ty: ignore[unresolved-attribute]
            .mark_line(strokeWidth=1, aria=False)
            .encode(x=x, y=y, color=colour)
        )
        dev = (
            alt.Chart(data.filter(pl.col("block") == "dev"))  # ty: ignore[unresolved-attribute]
            .mark_point(filled=True, size=40, aria=False)
            .encode(x=x, y=y, color=colour)
        )
        seal = (
            alt.Chart(data.filter(pl.col("block") == "sealed"))  # ty: ignore[unresolved-attribute]
            .mark_point(filled=False, size=40, strokeWidth=1.8, aria=False)
            .encode(x=x, y=y, color=colour)
        )
        panels.append(
            alt.layer(lines, dev, seal).properties(
                width=PLOT_WIDTH,
                height=160,
                title=alt.TitleParams(SERIES_LABEL[series], fontSize=12, anchor="start"),
            )
        )
    wide = sub.pivot(on="model", index=["time_series_id", "month", "block"], values="crps")
    worse = wide.filter(pl.col("R") > pl.col("climatology"))
    title = (
        f"Arm R scores worse than the climatology in {worse.height} of {wide.height} series-folds"
    )
    subtitle = (
        "Mean CRPS per fold of arm R and of the month-by-half-hour climatology (points of "
        "capacity; lower is better). Filled dot: development fold. Hollow dot: sealed fold."
    )
    chart = alt.vconcat(*panels, spacing=14).properties(
        title=titled(title=title, subtitle=subtitle)
    )
    caption = (
        f"{title}. Each dot is one fold's mean CRPS at one series; a series-fold is one series in "
        "one fold (2 series, 25 folds)."
    )
    return chart, caption


# --- driver --------------------------------------------------------------------------------------


def run(*, args: argparse.Namespace) -> None:
    """Draw and save every figure, and write the manifest."""
    verdict = json.loads((scores_dir() / "verdict.json").read_text())
    sealed = json.loads((scores_dir() / "sealed" / "result.json").read_text())
    out: Path = args.out
    manifest: list[dict[str, Any]] = []

    def finish(
        *, name: str, built: tuple[alt.TopLevelMixin, str], x: str, y: str, **extra: Any
    ) -> None:
        chart, caption = built
        save(chart=chart, out=out, name=name)
        manifest.append({"name": f"{name}.svg", "caption": caption, "x": x, "y": y, **extra})

    finish(
        name="contrasts", built=contrasts(verdict=verdict, sealed=sealed),
        x="Arm CRPS minus arm R's CRPS, points of capacity (negative is better than arm R)",
        y="The four counted contrasts C1 to C4, development and sealed folds",
    )  # fmt: skip
    rows = read_rows(
        columns=[
            "time_series_id", "power_fcst_init_time", "model", "month", "crps13", "in90",
            "pinball_q01", "pinball_q05", "pinball_q95", "pinball_q99",
        ]
    )  # fmt: skip
    fold = per_fold_frame(rows=rows)
    finish(
        name="per_fold_differences", built=per_fold_differences(fold=fold),
        x="Origin month of the fold (25 folds)",
        y="Mean CRPS of arm RL, RG, or RZ minus arm R's, points of capacity",
    )  # fmt: skip
    truth = pl.read_parquet(scores_dir() / "truth.parquet")
    for series in SERIES:
        origins = typical_origins(rows=rows, series=series)
        chart, caption, chosen = forecast_examples(series=series, origins=origins, truth=truth)
        print(f"series {series}: origins {chosen}", flush=True)
        finish(
            name=f"forecast_examples_series_{series}", built=(chart, caption),
            x="Valid time (UTC); first 48 hours or 14 days from 12:00 UTC on the origin day",
            y="Power in points of capacity: median, 60% and 90% bands, cleaned readings",
            origins=chosen,
        )  # fmt: skip
    finish(
        name="tail_calibration", built=tail_calibration(rows=rows),
        x="Mean pinball loss (points of capacity) per level; share of readings in the 90% band (%)",
        y="The arms and the climatology, one dot row each",
    )  # fmt: skip
    finish(
        name="loss_histories", built=loss_histories(fold=args.loss_fold, seed=args.loss_seed),
        x="Epoch of the training stage",
        y="Training and validation negative log-likelihood",
        fold=args.loss_fold, seed=args.loss_seed,
    )  # fmt: skip
    finish(
        name="crps_against_climatology", built=against_climatology(fold=fold),
        x="Origin month of the fold (25 folds)",
        y="Mean CRPS of the fold, points of capacity",
    )  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {out / 'figures_manifest.json'}", flush=True)


def main() -> None:
    """Parse the command line and draw the figures."""
    run(args=parse_args())


if __name__ == "__main__":
    main()
