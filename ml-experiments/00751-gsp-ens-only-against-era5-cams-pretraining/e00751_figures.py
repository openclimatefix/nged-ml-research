"""Experiment 751: the write-up's figures, as optimised SVG files (CPU, read only).

Reads `$ROOT/scores/headline.json` (written by `e00751_report.py`), `$ROOT/scores/truth.parquet`
(written by `e00751_score.py`), the stored forecasts of every arm and seed, and the saved loss
histories, where `$ROOT` is `E751_ROOT` or the data folder. Writes SVG charts into
`docs/ml-experiments/00751-gsp-ens-only-against-era5-cams-pretraining/` (or `--out`), each run
through `npx svgo@4 --multipass --precision=1 --final-newline`:

- `crps_by_lead_day.svg`: the CRPS of each arm at each lead day, with month-block 95% intervals;
- `contrasts.svg`: the five contrasts C1 to C5 with the pre-registered intervals, at series 28 and
  (as secondary readings) at series 27;
- `contrasts_by_month.svg`: each contrast's point estimate in each origin month;
- `climatology_readout.svg`: each arm's CRPS at days 6 to 13 with real and climatological weather,
  and the difference with its paired month-block 95% interval;
- `smoothness.svg`: the mean absolute second difference of the median over half-hours;
- `loss_histories.svg`: training and validation loss against epoch of one fold and one seed per
  arm, with the epoch of the stored weights marked;
- `forecast_examples_series_28.svg` and `forecast_examples_series_27.svg`: for each grid supply
  point, each arm's forecast from a winter and a summer origin of the selection months, the first
  day and all 14 days, against the cleaned readings.

Series 27 and 28 are grid supply points (substations), not generators, so the charts name them and
put calendar dates on the axes.

Usage: python e00751_figures.py [--scope selection|all] [--winter-origin 2026-01-14]
    [--summer-origin 2026-06-10] [--loss-fold 2026-03] [--loss-seed 0] [--out DIR]
"""

import argparse
import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final, cast

import altair as alt
import e00751_common as mine
import e00751_score as score
import numpy as np
import polars as pl
from plotting import ocf_theme  # registers and enables the OCF theme

WIDTH: Final[int] = 680
"""`studies.charts.CONTENT_WIDTH_PX`, the width of the docs text column."""
PLOT_WIDTH: Final[int] = WIDTH - 90
DOCS: Final[Path] = mine.CODE_DIR.parents[1] / "docs" / "ml-experiments" / mine.NAME
SERIES_LABEL: Final[dict[int, str]] = {
    28: "Series 28 (Bicker Fen 132kV, D1; primary)",
    27: "Series 27 (Walpole 132kV, D6; secondary)",
}
GREY: Final[str] = "#6E6E6E"
ARM_LABEL: Final[dict[str, str]] = {
    "O": "ENS-only (arm O)",
    "R3L": "Arm R3L: long ENS history",
    "R3": "Arm R3: control",
}
ARM_COLOUR: Final[dict[str, str]] = {
    "O": ocf_theme.BRAND_ORANGE,
    "R3L": ocf_theme.DATA_BLUE,
    "R3": GREY,
}
ARM_ORDER: Final[list[str]] = [ARM_LABEL[a] for a in ("O", "R3L", "R3")]
ARM_RANGE: Final[list[str]] = [ARM_COLOUR[a] for a in ("O", "R3L", "R3")]
CONTRAST_LABEL: Final[dict[str, str]] = {
    "C1": "C1: ENS-only minus R3, days 0 to 5 (decides)",
    "C2": "C2: ENS-only minus R3, days 6 to 13",
    "C3": "C3: ENS-only minus R3L, days 0 to 5",
    "C4": "C4: R3L minus R3, days 0 to 13",
    "C5": "C5: ENS-only minus R3, days 0 to 13",
}
SCOPE_NOTE: Final[dict[str, str]] = {
    "selection": "Valid times before 2026-07-01 (the rows that decide the verdict).",
    "all": "All 12 monthly folds, 2025-11 to 2026-10 (descriptive).",
}
MODEL_LABEL: Final[dict[str, str]] = {
    "O": "ENS-only (arm O)",
    "R3L": "Arm R3L: long ENS history",
    "R3": "Arm R3: control",
    "climatology": "Climatology",
    "manual_heuristic": "Manual heuristic",
    "observed": "Cleaned readings",
}
LEAD_BANDS: Final[tuple[str, str]] = ("days 0 to 5", "days 6 to 13")
ROW_HEADER: Final[alt.Header] = alt.Header(
    labelOrient="top", labelAngle=0, labelAlign="left", labelFontSize=12, labelPadding=4
)
"""A row facet's label, above its panel, so it never covers the axis labels."""


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("selection", "all"), default="selection")
    parser.add_argument("--winter-origin", default="2026-01-14")
    parser.add_argument("--summer-origin", default="2026-06-10")
    parser.add_argument("--loss-fold", default="2026-03")
    parser.add_argument("--loss-seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DOCS)
    return parser.parse_args()


def save(*, chart: alt.TopLevelMixin, out: Path, name: str) -> None:
    """Write the chart as SVG, optimise it with svgo, and check its size.

    Args:
        chart: The chart.
        out: The folder.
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
    if size > 500_000:
        msg = f"{path} is {size:,} bytes, over the 500 KB limit"
        raise ValueError(msg)
    print(f"wrote {path} ({size:,} bytes)", flush=True)


def arm_colour_scale(*, title: str | None = None) -> alt.Color:
    """Return the colour encoding of the three arms, with the key above the plot."""
    return alt.Color(
        "arm_label:N",
        scale=alt.Scale(domain=ARM_ORDER, range=ARM_RANGE),
        title=title,
        legend=alt.Legend(orient="top", columns=3, title=None, labelLimit=200),
    )


# --- CRPS by lead day -----------------------------------------------------------------------------


def crps_by_lead_day(*, headline: dict[str, Any], scope: str) -> alt.TopLevelMixin:
    """Return each arm's CRPS at each lead day with 95% intervals, and its gap to arm R3."""
    rows = []
    for series, curve in headline["scope"][scope]["lead_day_curve"].items():
        rows += [
            {"series": SERIES_LABEL[int(series)], "arm_label": ARM_LABEL[r["arm"]], **r}
            for r in curve
        ]
    data = pl.DataFrame(rows, infer_schema_length=None).drop("arm")
    x = alt.X(
        "lead_day:Q",
        title="Lead day from the 12:00 UTC origin (0 is the first 24 hours)",
        axis=alt.Axis(values=list(range(14)), format="d", labelAngle=0),
    )
    colour = arm_colour_scale()
    band = (
        alt.Chart()  # ty: ignore[missing-attribute]
        .mark_area(opacity=0.15, aria=False)
        .encode(
            x=x,
            y=alt.Y(
                "lower_95:Q",
                title="CRPS (points of capacity; lower is better)",
                scale=alt.Scale(zero=False),
            ),
            y2="upper_95:Q",
            color=colour,
        )
    )
    line = (
        alt.Chart()  # ty: ignore[missing-attribute]
        .mark_line(point=True, aria=False)
        .encode(x=x, y="crps:Q", color=colour)
    )
    absolute = (
        alt.layer(band, line, data=data)
        .properties(width=PLOT_WIDTH, height=170)
        .facet(
            row=alt.Row("series:N", title=None, sort=list(SERIES_LABEL.values()), header=ROW_HEADER)
        )
        .resolve_scale(y="independent")
        .properties(title="CRPS of each arm, with 95% intervals that resample whole origin months")  # ty: ignore[missing-union-attribute]
    )
    gap_data = data.filter(pl.col("minus_r3").is_not_null())
    gap_band = (
        alt.Chart()  # ty: ignore[missing-attribute]
        .mark_area(opacity=0.2, aria=False)
        .encode(
            x=x,
            y=alt.Y(
                "minus_r3_lower_95:Q",
                title="CRPS minus arm R3's (points; below 0 is better)",
                scale=alt.Scale(zero=False),
            ),
            y2="minus_r3_upper_95:Q",
            color=colour,
        )
    )
    gap_line = (
        alt.Chart()  # ty: ignore[missing-attribute]
        .mark_line(point=True, aria=False)
        .encode(x=x, y="minus_r3:Q", color=colour)
    )
    zero = (
        alt.Chart()  # ty: ignore[missing-attribute]
        .mark_rule(color="#222222", strokeDash=[4, 3], aria=False)
        .encode(y=alt.datum(0))
    )
    gap = (
        alt.layer(gap_band, gap_line, zero, data=gap_data)
        .properties(width=PLOT_WIDTH, height=150)
        .facet(
            row=alt.Row("series:N", title=None, sort=list(SERIES_LABEL.values()), header=ROW_HEADER)
        )
        .resolve_scale(y="independent")
        .properties(title="The same CRPS minus arm R3's, with paired 95% intervals")  # ty: ignore[missing-union-attribute]
    )
    return alt.vconcat(absolute, gap, spacing=30).properties(
        title=alt.Title(
            "CRPS of the 10-seed average of each arm, by lead day",
            subtitle=[
                "Line: CRPS over the 13 delivery levels. Shade: 95% interval from resampling whole",
                "origin months. The arms share every row, so the lower panel's paired intervals",
                "are narrower. Dashed rule at 0: the same CRPS as arm R3. " + SCOPE_NOTE[scope],
            ],
        )
    )


# --- contrasts ------------------------------------------------------------------------------------


def contrast_frame(*, headline: dict[str, Any], scope: str) -> pl.DataFrame:
    """Return every contrast of every series in a scope as a frame."""
    rows = []
    for series, block in headline["scope"][scope]["contrasts"].items():
        for name, entry in block.items():
            c = entry["crps"]
            rows.append(
                {
                    "series": SERIES_LABEL[int(series)], "contrast": CONTRAST_LABEL[name],
                    "point": c["point"], "lower": c["lower"], "upper": c["upper"],
                    "half_width": c["half_width"],
                }
            )  # fmt: skip
    return pl.DataFrame(rows)


def contrasts(*, headline: dict[str, Any], scope: str) -> alt.TopLevelMixin:
    """Return the five contrasts with their pre-registered intervals, per series."""
    data = contrast_frame(headline=headline, scope=scope)
    order = list(CONTRAST_LABEL.values())
    y = alt.Y("contrast:N", sort=order, title=None, axis=alt.Axis(labelLimit=300))
    x_title = "CRPS difference, first arm minus second (points of capacity; below 0 favours first)"
    interval = (
        alt.Chart()  # ty: ignore[missing-attribute]
        .mark_rule(color=ocf_theme.DATA_BLUE, strokeWidth=2, aria=False)
        .encode(y=y, x=alt.X("lower:Q", title=x_title), x2="upper:Q")
    )
    point = (
        alt.Chart()  # ty: ignore[missing-attribute]
        .mark_point(filled=True, size=70, color=ocf_theme.DATA_BLUE, aria=False)
        .encode(y=y, x="point:Q")
    )
    zero = (
        alt.Chart()  # ty: ignore[missing-attribute]
        .mark_rule(color="#222222", strokeDash=[4, 3], aria=False)
        .encode(x=alt.datum(0))
    )
    layered = alt.layer(interval, point, zero, data=data).properties(
        width=PLOT_WIDTH - 180, height=150
    )
    return (
        layered.facet(
            row=alt.Row("series:N", title=None, sort=list(SERIES_LABEL.values()), header=ROW_HEADER)
        )
        .resolve_scale(x="independent")
        .properties(  # ty: ignore[missing-union-attribute]
            title=alt.Title(
                "The five planned contrasts of the 13-level CRPS",
                subtitle=[
                    "Dot: estimate. Line: pre-registered interval (99% quantile of Student's t on",
                    "7 degrees of freedom, times the root of the month-block bootstrap variance",
                    "plus the jackknife variance over seeds). Dashed rule at 0: no difference.",
                    "The prediction is +0.05 for C1. Series 27 is outside the family.",
                    SCOPE_NOTE[scope],
                ],
            )
        )
    )


def contrasts_by_month(*, headline: dict[str, Any]) -> alt.TopLevelMixin:
    """Return each contrast's point estimate in each origin month, per series."""
    charts = []
    for series, rows in headline["per_month_contrasts"].items():
        data = pl.DataFrame(rows).with_columns(
            contrast=pl.col("contrast").replace_strict(CONTRAST_LABEL),
            fold=pl.when(pl.col("month") >= score.FIRST_CONFIRMATION_FOLD)
            .then(pl.lit("Folds 2026-07 to 2026-10"))
            .otherwise(pl.lit("Folds 2025-11 to 2026-06")),
        )
        order = list(CONTRAST_LABEL.values())
        base = alt.Chart().encode(  # ty: ignore[missing-attribute]
            x=alt.X("month:O", title="Origin month", axis=alt.Axis(labelAngle=-45)),
            y=alt.Y(
                "difference:Q",
                title="CRPS difference (points)",
                axis=alt.Axis(tickCount=5, format=".1f"),
            ),
            color=alt.Color(
                "fold:N",
                scale=alt.Scale(
                    domain=["Folds 2025-11 to 2026-06", "Folds 2026-07 to 2026-10"],
                    range=[ocf_theme.DATA_BLUE, ocf_theme.BRAND_ORANGE],
                ),
                title=None,
                legend=alt.Legend(orient="top"),
            ),
        )
        dots = base.mark_point(filled=True, size=45, aria=False)
        zero = (
            alt.Chart()  # ty: ignore[missing-attribute]
            .mark_rule(color="#222222", strokeDash=[4, 3], aria=False)
            .encode(y=alt.datum(0))
        )
        panel = (
            alt.layer(dots, zero, data=data)  # ty: ignore[invalid-argument-type, missing-union-attribute]
            .properties(width=PLOT_WIDTH, height=75)
            .facet(row=alt.Row("contrast:N", title=None, sort=order, header=ROW_HEADER))
            .resolve_scale(y="independent")
            .properties(title=SERIES_LABEL[int(series)])
        )
        charts.append(panel)
    return alt.vconcat(*charts, spacing=30).properties(
        title=alt.Title(
            "Each contrast in each origin month",
            subtitle=[
                "Dot: CRPS difference of the 10-seed averages over the rows of that month's fold,",
                "first arm minus second (below 0 favours the first). No interval is drawn.",
                "Dashed rule at 0: no difference.",
            ],
        )
    )


# --- climatological-weather readout ---------------------------------------------------------------


def climatology_readout(*, headline: dict[str, Any], scope: str) -> alt.TopLevelMixin | None:
    """Return the CRPS with real and climatological weather, and their difference, per series."""
    body = headline["scope"][scope].get("climatology_readout", {})
    if not body:
        return None
    frame = pl.DataFrame(body["rows"]).with_columns(
        series=pl.col("series").replace_strict(SERIES_LABEL),
        arm_label=pl.col("arm").replace_strict(ARM_LABEL),
    )
    levels = frame.unpivot(
        index=["series", "arm_label"],
        on=["crps_real", "crps_clim"],
        variable_name="weather",
        value_name="crps",
    ).with_columns(
        weather=pl.col("weather").replace_strict(
            {"crps_real": "Real forecast weather", "crps_clim": "Climatological weather"}
        )
    )
    y = alt.Y("arm_label:N", sort=ARM_ORDER, title=None, axis=alt.Axis(labelLimit=300))
    level_chart = (
        alt.Chart(levels)  # ty: ignore[missing-attribute]
        .mark_point(filled=True, size=80, aria=False)
        .encode(
            y=y,
            x=alt.X(
                "crps:Q",
                title="CRPS at days 6 to 13 (points of capacity; lower is better)",
                scale=alt.Scale(zero=False),
                axis=alt.Axis(tickCount=5, format=".1f"),
            ),
            color=alt.Color(
                "weather:N",
                scale=alt.Scale(
                    domain=["Real forecast weather", "Climatological weather"],
                    range=[ocf_theme.DATA_BLUE, ocf_theme.BRAND_ORANGE],
                ),
                title=None,
                legend=alt.Legend(orient="top"),
            ),
            shape=alt.Shape(
                "weather:N",
                scale=alt.Scale(
                    domain=["Real forecast weather", "Climatological weather"],
                    range=["circle", "diamond"],
                ),
                legend=None,
            ),
        )
        .properties(width=PLOT_WIDTH - 140, height=95)
        .facet(
            row=alt.Row("series:N", title=None, sort=list(SERIES_LABEL.values()), header=ROW_HEADER)
        )
        .resolve_scale(x="independent")
    )
    interval = (
        alt.Chart()  # ty: ignore[missing-attribute]
        .mark_rule(color=ocf_theme.DATA_BLUE, strokeWidth=2, aria=False)
        .encode(
            y=y,
            x=alt.X(
                "lower_95:Q",
                title="CRPS with climatological weather minus CRPS with real weather (points)",
            ),
            x2="upper_95:Q",
        )
    )
    point = (
        alt.Chart()  # ty: ignore[missing-attribute]
        .mark_point(filled=True, size=70, color=ocf_theme.DATA_BLUE, aria=False)
        .encode(y=y, x="clim_minus_real:Q")
    )
    zero = (
        alt.Chart()  # ty: ignore[missing-attribute]
        .mark_rule(color="#222222", strokeDash=[4, 3], aria=False)
        .encode(x=alt.datum(0))
    )
    difference = (
        alt.layer(interval, point, zero, data=frame)
        .properties(width=PLOT_WIDTH - 140, height=95)
        .facet(
            row=alt.Row("series:N", title=None, sort=list(SERIES_LABEL.values()), header=ROW_HEADER)
        )
        .resolve_scale(x="independent")
    )
    return alt.vconcat(level_chart, difference, spacing=30).properties(  # ty: ignore[invalid-argument-type]
        title=alt.Title(
            "What the arms do with the long-lead weather: days 6 to 13",
            subtitle=[
                "Each arm is scored twice, with its 14 ENS weather columns real and then replaced",
                "by their month-by-half-hour climatology. Above 0 on the lower panel: the real",
                "weather helps. Line: 95% paired interval from resampling whole origin months;",
                "an arm moves when the line excludes 0. " + SCOPE_NOTE[scope],
            ],
        )
    )


# --- smoothness -----------------------------------------------------------------------------------


def smoothness(*, headline: dict[str, Any], scope: str) -> alt.TopLevelMixin:
    """Return the mean absolute second difference of each model's median, per series and band."""
    frame = (
        pl.DataFrame(headline["scope"][scope]["smoothness"])
        .filter(pl.col("model").is_in(list(MODEL_LABEL)))
        .with_columns(
            series=pl.col("time_series_id").replace_strict(SERIES_LABEL),
            model_label=pl.col("model").replace_strict(MODEL_LABEL),
        )
    )
    chart = (
        alt.Chart(frame)  # ty: ignore[missing-attribute]
        .mark_point(filled=True, size=80, aria=False)
        .encode(
            y=alt.Y("model_label:N", sort=list(MODEL_LABEL.values()), title=None),
            x=alt.X(
                "d2:Q",
                title="Mean absolute second difference of the median (points of capacity)",
                scale=alt.Scale(zero=True),
                axis=alt.Axis(tickCount=5, format=".1f"),
            ),
            color=alt.Color(
                "lead_band:N",
                scale=alt.Scale(
                    domain=list(LEAD_BANDS), range=[ocf_theme.DATA_BLUE, ocf_theme.BRAND_ORANGE]
                ),
                title=None,
                legend=alt.Legend(orient="top"),
            ),
            shape=alt.Shape(
                "lead_band:N",
                scale=alt.Scale(domain=list(LEAD_BANDS), range=["circle", "diamond"]),
                legend=None,
            ),
        )
        .properties(width=PLOT_WIDTH - 100, height=170)
        .facet(
            row=alt.Row("series:N", title=None, sort=list(SERIES_LABEL.values()), header=ROW_HEADER)
        )
        .resolve_scale(x="independent")
    )
    return chart.properties(
        title=alt.Title(
            "How smooth each median forecast is over half-hours",
            subtitle=[
                "Mean over half-hours of |m(t+1) - 2 m(t) + m(t-1)| of the median m, in points of",
                "capacity; smaller is smoother. The cleaned readings are shown for scale.",
                SCOPE_NOTE[scope],
            ],
        )
    )


# --- loss histories -------------------------------------------------------------------------------


def loss_histories(*, fold: str, seed: int) -> alt.TopLevelMixin:
    """Return the training and validation loss of one fold and seed, per arm and stage."""
    rows, best = [], []
    for arm in ("O", "R3L", "R3"):
        for stage in (score.early_stage(arm=arm), "finetune"):
            path = score.loss_history_dir(arm=arm, stage=stage) / f"{fold}_s{seed}.json"
            if not path.exists():
                continue
            body = json.loads(path.read_text())
            stage_label = (
                "Fine-tune" if stage == "finetune" else "Stage A" if stage == "stageA" else "Step 2"
            )
            for e in body["epochs"]:
                for kind, key in (("Training", "train"), ("Validation", "val")):
                    rows.append(
                        {
                            "arm_label": ARM_LABEL[arm], "stage": f"{stage_label} ({arm})",
                            "epoch": e["epoch"], "loss": e[key], "kind": kind,
                        }
                    )  # fmt: skip
            stored = next(e for e in body["epochs"] if e["epoch"] == body["best_epoch"])
            best.append(
                {
                    "arm_label": ARM_LABEL[arm], "stage": f"{stage_label} ({arm})",
                    "epoch": body["best_epoch"], "loss": stored["val"], "kind": "Validation",
                }
            )  # fmt: skip
    kinds = ["Training", "Validation"]
    colour = alt.Color(
        "kind:N",
        scale=alt.Scale(domain=kinds, range=[ocf_theme.DATA_BLUE, ocf_theme.BRAND_ORANGE]),
        title=None,
        legend=alt.Legend(orient="top"),
    )
    x = alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1, format="d"))
    y = alt.Y("loss:Q", title="Negative log-likelihood", scale=alt.Scale(zero=False))
    lines = (
        alt.Chart()  # ty: ignore[missing-attribute]
        .mark_line(strokeWidth=1.5, aria=False)
        .encode(x=x, y=y, color=colour)
    )
    dots = (
        alt.Chart(pl.DataFrame(best))  # ty: ignore[missing-attribute]
        .mark_point(filled=True, size=70, shape="diamond", aria=False)
        .encode(x=x, y=y, color=colour)
    )
    panels = []
    data = pl.DataFrame(rows)
    for arm in ("O", "R3L", "R3"):
        for stage in (score.early_stage(arm=arm), "finetune"):
            label = (
                "Fine-tune" if stage == "finetune" else "Stage A" if stage == "stageA" else "Step 2"
            )
            name = f"{label} ({arm})"
            sub = data.filter(pl.col("stage") == name)
            if sub.is_empty():
                continue
            marked = dots.properties(data=pl.DataFrame(best).filter(pl.col("stage") == name))
            panels.append(
                alt.layer(lines.properties(data=sub), marked).properties(
                    width=PLOT_WIDTH // 2 - 60,
                    height=120,
                    title=alt.TitleParams(f"{arm}: {label}", fontSize=12),
                )
            )
    pairs = [alt.hconcat(*panels[i : i + 2], spacing=10) for i in range(0, len(panels), 2)]
    return alt.vconcat(*pairs, spacing=14).properties(
        title=alt.Title(
            f"Training and validation loss of the {fold} fold, seed {seed}",
            subtitle=[
                "Training: the stored loss with dropout on (flat weights in stage A and step 2,",
                "recency-weighted in the fine-tune), plus the penalty terms, averaged over",
                "batches. Validation: the unweighted loss on the held-out weeks. Diamond: the",
                "epoch of the stored weights.",
            ],
        )
    )


# --- example forecasts ----------------------------------------------------------------------------


def example_data(
    *,
    arm: str,
    series: int,
    origin: datetime,
    truth: pl.DataFrame,
    capacity: float,
    seeds: list[int],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return one origin's seed-averaged quantiles and the readings, in MW.

    Args:
        arm: The arm.
        series: The series.
        origin: The 12:00 UTC origin.
        truth: The cleaned observed share of capacity.
        capacity: The series' capacity in MW.
        seeds: The seeds to average.

    Returns:
        The averaged forecast (valid time and q05, q20, q50, q80, q95), and the readings (valid
        time and power).
    """
    month = origin.strftime("%Y-%m")
    columns = ["q05", "q20", "q50", "q80", "q95"]
    levels = list(score.DELIVERY_COLUMNS)
    frames = [
        score.read_window(path=score.seed_dir(arm=arm) / f"{month}_s{seed}.parquet").filter(
            pl.col("time_series_id") == series, pl.col("power_fcst_init_time") == origin
        )
        for seed in seeds
    ]
    stacked = np.stack([f.select(levels).to_numpy().astype(np.float64) for f in frames])
    averaged = np.sort(stacked.mean(axis=0), axis=1) * capacity
    valid = frames[0]["valid_time"]
    mean = pl.DataFrame({"valid_time": valid}).with_columns(
        *[pl.Series(c, averaged[:, levels.index(c)]) for c in columns]
    )
    start, end = valid.min(), valid.max()
    readings = truth.filter(
        pl.col("time_series_id") == series, pl.col("valid_time").is_between(start, end)
    ).select("valid_time", power=pl.col("observed") * capacity)
    return mean.sort("valid_time"), readings


def example_panel(
    *, data: tuple[pl.DataFrame, pl.DataFrame], days: int, title: str, colour: str
) -> alt.LayerChart:
    """Return one panel of the first `days` days of a forecast against the readings."""
    mean, readings = data
    end = mean["valid_time"].min() + timedelta(days=days)  # ty: ignore[unsupported-operator]
    mean = mean.filter(pl.col("valid_time") < end)
    readings = readings.filter(pl.col("valid_time") < end)
    axis = (
        alt.Axis(format="%a %H:%M", tickCount=6, labelAngle=0)
        if days <= 2
        else alt.Axis(format="%a %d %b", tickCount={"interval": "day", "step": 2}, labelAngle=0)
    )
    x = alt.X("valid_time:T", title=None, axis=axis)
    band90 = (
        alt.Chart(mean)  # ty: ignore[missing-attribute]
        .mark_area(color=colour, opacity=0.2, aria=False)
        .encode(
            x=x,
            y=alt.Y("q05:Q", title="Power (MW)"),
            y2="q95:Q",
        )
    )
    band60 = (
        alt.Chart(mean)  # ty: ignore[missing-attribute]
        .mark_area(color=colour, opacity=0.35, aria=False)
        .encode(x=x, y="q20:Q", y2="q80:Q")
    )
    median = (
        alt.Chart(mean)  # ty: ignore[missing-attribute]
        .mark_line(color=colour, strokeWidth=1.5, aria=False)
        .encode(x=x, y="q50:Q")
    )
    obs = (
        alt.Chart(readings)  # ty: ignore[missing-attribute]
        .mark_line(color="#222222", strokeWidth=1, aria=False)
        .encode(x=x, y="power:Q")
    )
    layered = alt.layer(band90, band60, median, obs).properties(
        width=PLOT_WIDTH, height=110, title=alt.TitleParams(title, fontSize=12)
    )
    return cast("alt.LayerChart", layered)  # `properties` is typed as returning a union


def forecast_examples(
    *, series: int, origins: dict[str, datetime], truth: pl.DataFrame, capacity: float,
    seeds: list[int],
) -> alt.TopLevelMixin:  # fmt: skip
    """Return, for each season and arm, a first-day panel and a 14-day panel, for one series."""
    panels = []
    for season, origin in origins.items():
        stamp = origin.strftime("%d %B %Y")
        for arm in ("O", "R3L", "R3"):
            data = example_data(
                arm=arm, series=series, origin=origin, truth=truth, capacity=capacity, seeds=seeds
            )
            for days, text in ((1, "first day"), (14, "all 14 days")):
                panels.append(
                    example_panel(
                        data=data, days=days, colour=ARM_COLOUR[arm],
                        title=f"{season}, arm {arm}: {text} from 12:00 UTC on {stamp}",
                    )
                )  # fmt: skip
    return alt.vconcat(*panels, spacing=14).properties(
        title=alt.Title(
            [f"{SERIES_LABEL[series]}:", "forecasts of each arm against the cleaned readings"],
            subtitle=[
                "Black: cleaned readings. Coloured line: median of the seed-averaged quantiles",
                "of one arm (orange O, blue R3L, grey R3); dark shade: its 20% to 80% quantiles;",
                "light shade: its 5% to 95% quantiles.",
            ],
        )
    )


def run(*, args: argparse.Namespace) -> None:
    """Draw and save every figure."""
    headline = json.loads((score.scores_dir() / "headline.json").read_text())
    out: Path = args.out
    scope: str = args.scope
    save(chart=crps_by_lead_day(headline=headline, scope=scope), out=out, name="crps_by_lead_day")
    save(chart=contrasts(headline=headline, scope=scope), out=out, name="contrasts")
    if "per_month_contrasts" in headline:
        save(chart=contrasts_by_month(headline=headline), out=out, name="contrasts_by_month")
    readout = climatology_readout(headline=headline, scope=scope)
    if readout is not None:
        save(chart=readout, out=out, name="climatology_readout")
    save(chart=smoothness(headline=headline, scope=scope), out=out, name="smoothness")
    save(
        chart=loss_histories(fold=args.loss_fold, seed=args.loss_seed),
        out=out,
        name="loss_histories",
    )
    truth, capacity = score.load_truth()
    seeds = [int(s) for s in headline["seeds"]]
    origins = {
        "Winter": datetime.fromisoformat(args.winter_origin).replace(hour=12, tzinfo=UTC),
        "Summer": datetime.fromisoformat(args.summer_origin).replace(hour=12, tzinfo=UTC),
    }
    for series in score.SERIES:
        chart = forecast_examples(
            series=series, origins=origins, truth=truth, capacity=capacity[series], seeds=seeds
        )
        save(chart=chart, out=out, name=f"forecast_examples_series_{series}")


def main() -> None:
    """Parse the arguments and draw the figures."""
    run(args=parse_args())


if __name__ == "__main__":
    main()
