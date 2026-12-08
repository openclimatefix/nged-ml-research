# ruff: noqa: E501, PERF401
"""Experiment 753: the write-up's figures, as optimised SVG files (CPU, read only).

Reads `<top root>/scores/headline.json` and `scores/checks.json` (written by `e00753_report.py` and
`e00753_checks.py`), the stored forecasts of every seed of the control and arms X and S, the saved
loss histories, the fitted clip levels, PV_Live's load factor, and the cleaned readings. Writes SVG
charts into `docs/ml-experiments/00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/` (or
`--out`), each run through `npx svgo@4 --multipass --precision=1 --final-newline`:

- `headline_contrast.svg`: each arm's CRPS minus the control's, with the interval that decides;
- `seed_pairs.svg`: the 10 seed pairs of each arm minus the control, series 28;
- `crps_by_lead.svg`: the CRPS by lead band of the control, arm X, arm S, and climatology;
- `forecast_examples_series_28.svg` and `forecast_examples_series_27.svg`: a day-ahead and a
  14-day forecast from a winter and a summer origin, with the medians of the control, arm X, and
  arm S, the bands of arm S, and the cleaned readings;
- `sunny_day_clip_series_28.svg` and `cloudy_day_series_28.svg`: for one day, the column `u`, its
  soft minimum with `k_g`, PV_Live's load factor, and the three medians;
- `kg_distribution.svg`: the fitted clip level of every saved arm S network;
- `aux_loss_history.svg`: the auxiliary validation loss of every arm X pre-training fit;
- `loss_histories.svg`: the fine-tuning loss of arm X and arm S in one fold;
- `top_decile_error.svg`: the error of the median in the top decile of PV_Live's load factor;
- `smoothness_and_edges.svg`: the smoothness and the window-edge step statistics.

Series 27 and 28 are grid supply points (substations), not generators, so the charts name them and
put calendar dates on the axes. PV_Live is public data.

In smoke mode (`E753_SMOKE=1`) the figures read the smoke run's scores, use validation dates (the
example origins and clip-chart days of `SMOKE_DATES`), and write into `<top root>/figures/`, never
into the docs folder.

Usage: python e00753_figures.py [--winter-origin 2026-01-14] [--summer-origin 2026-06-10]
    [--sunny-day 2026-06-10] [--cloudy-day 2026-05-12] [--loss-fold 2026-03] [--out DIR]
"""

import argparse
import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final, cast

import altair as alt
import e00753_columns as columns
import e00753_common as mine
import e00753_score as score
import numpy as np
import polars as pl
from plotting import ocf_theme  # registers and enables the OCF theme

WIDTH: Final[int] = 680
"""`studies.charts.CONTENT_WIDTH_PX`, the width of the docs text column."""
PLOT_WIDTH: Final[int] = WIDTH - 80
DOCS: Final[Path] = mine.CODE_DIR.parents[1] / "docs" / "ml-experiments" / mine.NAME
SERIES_LABEL: Final[dict[int, str]] = {
    28: "Series 28 (Bicker Fen 132kV, D1)",
    27: "Series 27 (Walpole 132kV, D6)",
}
SYSTEM_LABEL: Final[dict[str, str]] = {
    "C_avg": "Control (experiment 750's arm R)",
    "X_avg": "Arm X (PV_Live auxiliary target)",
    "S_avg": "Arm S (clipped solar column)",
    "climatology": "Climatology",
}
SYSTEM_COLOUR: Final[dict[str, str]] = {
    "Control (experiment 750's arm R)": "#666666",
    "Arm X (PV_Live auxiliary target)": ocf_theme.DATA_BLUE,
    "Arm S (clipped solar column)": ocf_theme.BRAND_ORANGE,
    "Climatology": ocf_theme.DATA_GREEN,
}
ARM_LABEL: Final[dict[str, str]] = {
    "X": "Arm X minus control",
    "S": "Arm S minus control",
}
LEAD_ORDER: Final[list[str]] = [f"days {a} to {b}" for a, b in score.LEAD_BANDS_DAYS]
GREY: Final[str] = "#9A9A9A"
DAY_MEDIANS: Final[tuple[str, ...]] = ("C", "X", "S")


FULL_DATES: Final[dict[str, str]] = {
    "winter": "2026-01-14",
    "summer": "2026-06-10",
    "sunny": "2026-06-10",
    "cloudy": "2026-05-12",
}
"""The test-month dates of the examples (the origin days, and the days of the clip charts)."""
SMOKE_DATES: Final[dict[str, str]] = {
    "winter": "2024-12-04",
    "summer": "2025-05-21",
    "sunny": "2025-05-22",
    "cloudy": "2025-05-20",
}
"""Dates that the smoke run's validation forecasts hold (origins run in weeks from 2024-06-17)."""


def smoke_out() -> Path:
    """Return the smoke run's figure folder, under its scratch root."""
    return mine.top_root() / "figures"


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    smoke = mine.is_smoke()
    dates = SMOKE_DATES if smoke else FULL_DATES
    parser.add_argument("--winter-origin", default=dates["winter"])
    parser.add_argument("--summer-origin", default=dates["summer"])
    parser.add_argument("--sunny-day", default=dates["sunny"])
    parser.add_argument("--cloudy-day", default=dates["cloudy"])
    parser.add_argument("--loss-fold", default=mine.SMOKE_MONTH if smoke else "2026-03")
    parser.add_argument("--out", type=Path, default=smoke_out() if smoke else DOCS)
    args = parser.parse_args()
    if smoke and args.out.resolve() == DOCS.resolve():
        msg = "smoke mode must not write into the docs folder"
        raise ValueError(msg)
    return args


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


def headline_contrast(*, headline: dict[str, Any]) -> alt.TopLevelMixin:
    """Return each arm's CRPS minus the control's with its decision interval, per series."""
    rows = []
    for body in headline["primary"].values():
        rows.append(
            {
                "series": SERIES_LABEL[body["series"]],
                "arm": ARM_LABEL[body["arm"]],
                "point": body["point"],
                "lower": body["lower"],
                "upper": body["upper"],
            }
        )
    y = alt.Y("arm:N", title=None, sort=list(ARM_LABEL.values()))
    zero_frame = pl.DataFrame({"x": [0.0]})
    size_frame = pl.DataFrame({"x": [headline["size_points"]]})
    panels = []
    for label in SERIES_LABEL.values():
        base = alt.Chart(pl.DataFrame([r for r in rows if r["series"] == label]))  # ty: ignore[unresolved-attribute]
        interval = base.mark_rule(strokeWidth=3, color=ocf_theme.BRAND_ORANGE, aria=False).encode(  # ty: ignore[unresolved-attribute]
            y=y,
            x=alt.X(
                "lower:Q",
                title="CRPS minus the control's (points of capacity; below 0 is better)",
            ),
            x2="upper:Q",
        )
        point = base.mark_point(filled=True, size=80, color="#222222", aria=False).encode(  # ty: ignore[unresolved-attribute]
            y=y, x="point:Q"
        )
        zero = (
            alt.Chart(zero_frame)  # ty: ignore[unresolved-attribute]
            .mark_rule(color="#666666", aria=False)
            .encode(x="x:Q")
        )
        size = (
            alt.Chart(size_frame)  # ty: ignore[unresolved-attribute]
            .mark_rule(color="#666666", strokeDash=[4, 3], aria=False)
            .encode(x="x:Q")
        )
        panels.append(
            alt.layer(interval, point, zero, size).properties(
                width=PLOT_WIDTH, height=90, title=label
            )
        )
    return (
        alt.vconcat(*panels, spacing=25)
        .resolve_scale(x="shared")
        .properties(
            title=alt.Title(
                "CRPS of each arm's 10-seed average minus the control's",
                subtitle=[
                    "Dot: point estimate. Orange: interval that includes data and seed variance",
                    "(95% family-wise). Solid rule: zero. Dashed rule: the predicted size of -0.05.",
                    "Primary rows: series 28 decides; series 27 is descriptive.",
                ],
            )
        )
    )


def seed_pairs(*, headline: dict[str, Any]) -> alt.TopLevelMixin:
    """Return the 10 seed pairs of each arm minus the control at series 28."""
    rows = []
    for arm in ("X", "S"):
        body = headline["primary"][f"{arm}_28"]
        for seed, value in enumerate(body["seed_pairs"]):
            rows.append({"arm": ARM_LABEL[arm], "seed": seed, "difference": value})
    base = alt.Chart(pl.DataFrame(rows))  # ty: ignore[unresolved-attribute]
    dots = base.mark_point(filled=True, size=60, aria=False).encode(  # ty: ignore[unresolved-attribute]
        x=alt.X("seed:O", title="Seed", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("difference:Q", title="CRPS minus the control's, same seed (points)"),
        color=alt.Color(
            "arm:N",
            scale=alt.Scale(
                domain=list(ARM_LABEL.values()), range=[ocf_theme.DATA_BLUE, ocf_theme.BRAND_ORANGE]
            ),
            title=None,
            legend=alt.Legend(orient="top", labelLimit=0),
        ),
    )
    zero = (
        alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(color="#666666", aria=False).encode(y="y:Q")  # ty: ignore[unresolved-attribute]
    )  # ty: ignore[unresolved-attribute]
    return alt.layer(dots, zero).properties(
        width=PLOT_WIDTH,
        height=230,
        title=alt.Title(
            "Series 28: each seed's CRPS minus the control's CRPS of the same seed",
            subtitle=["Primary rows, selection months. A dot below the rule is a gain."],
        ),
    )


def crps_by_lead(*, headline: dict[str, Any]) -> alt.TopLevelMixin:
    """Return the CRPS by lead band of the control, both arms, and climatology."""
    rows = [
        {
            "series": SERIES_LABEL[r["time_series_id"]],
            "system": SYSTEM_LABEL[r["model"]],
            "lead_band": r["lead_band"],
            "crps": r["crps13"],
        }
        for r in headline["by_lead_band"]
        if r["model"] in SYSTEM_LABEL
    ]
    domain = list(SYSTEM_COLOUR)
    chart = (
        alt.Chart(pl.DataFrame(rows))  # ty: ignore[unresolved-attribute]
        .mark_line(point=True, aria=False)
        .encode(
            x=alt.X(
                "lead_band:N",
                sort=LEAD_ORDER,
                title="Lead from the 12:00 UTC origin",
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y("crps:Q", title="CRPS (points of capacity; lower is better)"),
            color=alt.Color(
                "system:N",
                scale=alt.Scale(domain=domain, range=[SYSTEM_COLOUR[d] for d in domain]),
                title=None,
                legend=alt.Legend(orient="top", columns=2, labelLimit=0),
            ),
        )
        .properties(width=PLOT_WIDTH, height=190)
    )
    return chart.facet(
        spacing=25, row=alt.Row("series:N", title=None, sort=list(SERIES_LABEL.values()))
    ).properties(
        title=alt.Title(
            "CRPS over NGED's 13 delivery levels by lead band",
            subtitle=["10-seed averages, valid times before 2026-07-01, all origins."],
        )
    )


def read_day(*, model: str, series: int, origin: datetime, capacity: float) -> pl.DataFrame:
    """Return one origin's 10-seed quantile average of one model, in MW."""
    month = mine.SMOKE_MONTH if mine.is_smoke() else origin.strftime("%Y-%m")
    columns_q = ["q05", "q20", "q50", "q80", "q95"]
    frames = [
        score.read_window(path=score.model_dir(model=model) / f"{month}_s{seed}.parquet").filter(
            pl.col("time_series_id") == series, pl.col("power_fcst_init_time") == origin
        )
        for seed in mine.active_seeds()
    ]
    return (
        pl.concat(frames)
        .group_by("valid_time")
        .agg(pl.col(*columns_q).mean())
        .sort("valid_time")
        .with_columns(pl.col(*columns_q) * capacity)
    )


def readings_between(
    *, truth: pl.DataFrame, series: int, start: datetime, end: datetime, capacity: float
) -> pl.DataFrame:
    """Return the cleaned readings of one series between two times, in MW."""
    return truth.filter(
        pl.col("time_series_id") == series, pl.col("valid_time").is_between(start, end)
    ).select("valid_time", power=pl.col("observed") * capacity)


def example_panel(
    *, series: int, origin: datetime, days: int, title: str, truth: pl.DataFrame, capacity: float
) -> alt.LayerChart:
    """Return one panel of the first `days` days of three forecasts against the readings."""
    medians, bands = [], None
    for model in DAY_MEDIANS:
        day = read_day(model=model, series=series, origin=origin, capacity=capacity)
        day = day.filter(pl.col("valid_time") < origin + timedelta(days=days))
        if days > 2:
            day = day.filter(pl.col("valid_time").dt.minute() == 0)
        medians.append(day.select("valid_time", "q50", system=pl.lit(SYSTEM_LABEL[f"{model}_avg"])))
        if model == "S":
            bands = day
    readings = readings_between(
        truth=truth,
        series=series,
        start=origin,
        end=origin + timedelta(days=days),
        capacity=capacity,
    )
    axis = (
        alt.Axis(format="%a %d %b %H:%M", tickCount=5, labelAngle=0)
        if days <= 2
        else alt.Axis(format="%a %d %b", tickCount={"interval": "day", "step": 2}, labelAngle=0)
    )
    x = alt.X("valid_time:T", title=None, axis=axis)
    domain = [SYSTEM_LABEL[f"{m}_avg"] for m in DAY_MEDIANS]
    band90 = (
        alt.Chart(bands)  # ty: ignore[unresolved-attribute]
        .mark_area(color=ocf_theme.BRAND_ORANGE, opacity=0.18, aria=False)
        .encode(x=x, y=alt.Y("q05:Q", title="MW"), y2="q95:Q")
    )
    lines = (
        alt.Chart(pl.concat(medians))  # ty: ignore[unresolved-attribute]
        .mark_line(strokeWidth=1.4, aria=False)
        .encode(
            x=x,
            y="q50:Q",
            color=alt.Color(
                "system:N",
                scale=alt.Scale(domain=domain, range=[SYSTEM_COLOUR[d] for d in domain]),
                title=None,
                legend=alt.Legend(orient="top", columns=1, labelLimit=0),
            ),
        )
    )
    obs = (
        alt.Chart(readings)  # ty: ignore[unresolved-attribute]
        .mark_line(color="#222222", strokeWidth=1, aria=False)
        .encode(x=x, y="power:Q")
    )
    layered = alt.layer(band90, lines, obs).properties(width=PLOT_WIDTH, height=130, title=title)
    return cast("alt.LayerChart", layered)


def forecast_examples(
    *, series: int, origins: dict[str, datetime], truth: pl.DataFrame, capacity: float
) -> alt.TopLevelMixin:
    """Return a day-ahead and a 14-day panel from each origin, for one series."""
    panels = []
    for season, origin in origins.items():
        stamp = origin.strftime("%d %B %Y")
        for days, label in ((1, "first day"), (14, "all 14 days")):
            panels.append(
                example_panel(
                    series=series,
                    origin=origin,
                    days=days,
                    title=f"{season}: {label} from 12:00 UTC on {stamp}",
                    truth=truth,
                    capacity=capacity,
                )
            )
    return alt.vconcat(*panels, spacing=18).properties(
        title=alt.Title(
            f"{SERIES_LABEL[series]}: 10-seed medians against the cleaned readings",
            subtitle=[
                "Black: cleaned readings. Coloured lines: medians of the 10-seed quantile average.",
                "Orange shade: 5% to 95% quantiles of arm S.",
            ],
        )
    )


def clip_level(*, primary: int) -> float:
    """Return the median fitted `k_g` of arm S's fine-tuned networks, or the start value."""
    path = mine.arm_dir(arm="S") / "checks" / "kg_log.json"
    if not path.exists():
        return mine.K_START
    rows = [r for r in json.loads(path.read_text())["k_g"] if r["stage"] == "finetune"]
    return float(np.median([r["k_g"][primary] for r in rows])) if rows else mine.K_START


def clip_day(*, day: str, label: str, truth: pl.DataFrame, capacity: float) -> alt.TopLevelMixin:
    """Return one day at series 28: `u`, its soft minimum, PV_Live's load factor, and the medians."""
    series, primary = 28, 0
    origin = datetime.fromisoformat(day).replace(hour=12, tzinfo=UTC) - timedelta(days=1)
    start = origin + timedelta(hours=12)
    end = start + timedelta(hours=24)
    table = columns.read_node_summary(run_day=origin, series=series).filter(
        pl.col("valid_time").is_between(start, end)
    )
    grid = columns.load_solar_grid()
    labels = columns.pvlive_labels()
    valid = table["valid_time"]
    index = columns.grid_index_of(times=valid)
    u = columns.u_numpy(
        shortwave=table["mean_shortwave"].to_numpy(),
        ghi_cs=grid["ghi_cs"][primary, index],
        g_cs=grid["g_cs"][primary, index],
    )
    k = clip_level(primary=primary)
    soft = columns.softmin_numpy(u=u, k=np.full_like(u, k))
    lf = labels[primary, index] * mine.LOAD_FACTOR_SCALE[1] + mine.LOAD_FACTOR_SCALE[0]
    frame = pl.DataFrame({"valid_time": valid, "u": u, "softmin": soft, "pvlive": lf})
    long = frame.unpivot(on=["u", "softmin", "pvlive"], index="valid_time").with_columns(
        variable=pl.col("variable").replace(
            {
                "u": "u (ensemble-mean short-wave, tilt-corrected)",
                "softmin": f"soft minimum of u and k_g = {k:.2f}",
                "pvlive": "PV_Live load factor (GSP 24)",
            }
        )
    )
    x = alt.X("valid_time:T", title=None, axis=alt.Axis(format="%H:%M", labelAngle=0))
    top = (
        alt.Chart(long)  # ty: ignore[unresolved-attribute]
        .mark_line(aria=False)
        .encode(
            x=x,
            y=alt.Y("value:Q", title="Load factor"),
            color=alt.Color(
                "variable:N",
                title=None,
                legend=alt.Legend(orient="top", columns=1, labelLimit=0),
            ),
        )
        .properties(width=PLOT_WIDTH, height=170)
    )
    medians = []
    for model in DAY_MEDIANS:
        part = read_day(model=model, series=series, origin=origin, capacity=capacity)
        medians.append(
            part.filter(pl.col("valid_time").is_between(start, end)).select(
                "valid_time", "q50", system=pl.lit(SYSTEM_LABEL[f"{model}_avg"])
            )
        )
    readings = readings_between(truth=truth, series=series, start=start, end=end, capacity=capacity)
    domain = list(SYSTEM_COLOUR)[:3]
    bottom = alt.layer(
        alt.Chart(pl.concat(medians))  # ty: ignore[unresolved-attribute]
        .mark_line(aria=False)
        .encode(
            x=x,
            y=alt.Y("q50:Q", title="MW"),
            color=alt.Color(
                "system:N",
                scale=alt.Scale(domain=domain, range=[SYSTEM_COLOUR[d] for d in domain]),
                title=None,
                legend=alt.Legend(orient="top", columns=1, labelLimit=0),
            ),
        ),
        alt.Chart(readings)  # ty: ignore[unresolved-attribute]
        .mark_line(color="#222222", aria=False)
        .encode(x=x, y="power:Q"),
    ).properties(width=PLOT_WIDTH, height=170)
    return (
        alt.vconcat(top, bottom, spacing=20)
        .resolve_scale(color="independent")
        .properties(
            title=alt.Title(
                f"{label}: {day}, series 28, forecast from 12:00 UTC the day before",
                subtitle=["Black: cleaned readings."],
            )
        )
    )


def kg_distribution() -> alt.TopLevelMixin:
    """Return the fitted `k_g` of every saved arm S network, per grid supply point and stage."""
    body = json.loads((mine.arm_dir(arm="S") / "checks" / "kg_log.json").read_text())
    rows = [
        {
            "site": site,
            "stage": r["stage"],
            "k_g": r["k_g"][j],
        }
        for r in body["k_g"]
        for j, site in enumerate(columns.GRID_SITES)
    ]
    return (
        alt.Chart(pl.DataFrame(rows))  # ty: ignore[unresolved-attribute]
        .mark_circle(opacity=0.5, size=35, aria=False)
        .encode(
            x=alt.X("k_g:Q", title="Fitted clip level k_g (load-factor units)"),
            y=alt.Y("stage:N", title=None, sort=["pretrain", "step2", "finetune"]),
            color=alt.Color(
                "site:N",
                scale=alt.Scale(
                    domain=list(columns.GRID_SITES),
                    range=[ocf_theme.DATA_BLUE, ocf_theme.BRAND_ORANGE],
                ),
                title="Grid supply point",
            ),
        )
        .properties(
            width=PLOT_WIDTH,
            height=170,
            title=alt.Title(
                "Fitted clip level of every saved arm S network",
                subtitle=[f"The start value is {mine.K_START:.2f}, an assumed DC:AC ratio of 1.3."],
            ),
        )
    )


def aux_loss_history(*, fold: str) -> alt.TopLevelMixin:
    """Return arm X's auxiliary validation loss in pre-training, one line per seed."""
    folder = mine.arm_dir(arm="X") / "arm_R" / "work" / mine.GROUP / "loss_history" / "pretrain"
    rows, constants = [], []
    for seed in mine.active_seeds():
        body = json.loads((folder / f"{fold}_s{seed}.json").read_text())
        rows += [
            {"seed": seed, "epoch": e["epoch"], "loss": e["aux_val"]}
            for e in body["epochs"]
            if "aux_val" in e
        ]
        constants.append({"seed": seed, "loss": body["aux_constant_val"]})
    lines = (
        alt.Chart(pl.DataFrame(rows))  # ty: ignore[unresolved-attribute]
        .mark_line(strokeWidth=1, opacity=0.8, color=ocf_theme.DATA_BLUE, aria=False)
        .encode(
            x=alt.X(
                "epoch:Q", title="Pre-training epoch", axis=alt.Axis(tickMinStep=1, format="d")
            ),
            y=alt.Y("loss:Q", title="Auxiliary validation loss (half squared error)"),
            detail="seed:N",
        )
    )
    constant = (
        alt.Chart(pl.DataFrame(constants))  # ty: ignore[unresolved-attribute]
        .mark_rule(color=GREY, strokeDash=[4, 3], opacity=0.6, aria=False)
        .encode(y="loss:Q")
    )
    return alt.layer(lines, constant).properties(
        width=PLOT_WIDTH,
        height=230,
        title=alt.Title(
            f"Arm X, fold {fold}: auxiliary validation loss, one line per seed",
            subtitle=["Dashed grey: a constant predictor's loss on the same rows, per seed."],
        ),
    )


def loss_histories(*, fold: str) -> alt.TopLevelMixin:
    """Return the fine-tuning loss of arm X and arm S in one fold, one line per seed."""
    rows = []
    for arm in ("X", "S"):
        folder = mine.arm_dir(arm=arm) / "arm_R" / "work" / mine.GROUP / "loss_history" / "finetune"
        for seed in mine.active_seeds():
            body = json.loads((folder / f"{fold}_s{seed}.json").read_text())
            for e in body["epochs"]:
                rows.append(
                    {"arm": f"Arm {arm}", "seed": seed, "epoch": e["epoch"], "kind": "Training",
                     "loss": e["train"]}
                )  # fmt: skip
                rows.append(
                    {"arm": f"Arm {arm}", "seed": seed, "epoch": e["epoch"], "kind": "Validation",
                     "loss": e["val"]}
                )  # fmt: skip
    chart = (
        alt.Chart(pl.DataFrame(rows))  # ty: ignore[unresolved-attribute]
        .mark_line(strokeWidth=1, opacity=0.7, aria=False)
        .encode(
            x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1, format="d")),
            y=alt.Y("loss:Q", title="Negative log-likelihood", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(
                    domain=["Training", "Validation"],
                    range=[ocf_theme.DATA_BLUE, ocf_theme.BRAND_ORANGE],
                ),
                title=None,
                legend=alt.Legend(orient="top"),
            ),
            detail="seed:N",
        )
        .properties(width=PLOT_WIDTH, height=200)
    )
    return chart.facet(row=alt.Row("arm:N", title=None)).properties(
        title=alt.Title(f"Fine-tuning loss of the {fold} fold, one line per seed (10 seeds)")
    )


def top_decile_error(*, checks: dict[str, Any]) -> alt.TopLevelMixin:
    """Return the mean of reading minus median in the top decile of PV_Live's load factor."""
    rows = []
    for series, body in checks["top_decile"].items():
        for model, values in body["models"].items():
            rows.append(
                {
                    "series": SERIES_LABEL[int(series)],
                    "system": SYSTEM_LABEL[f"{model}_avg"],
                    "error": values["mean_reading_minus_median_points"],
                }
            )
    domain = list(SYSTEM_COLOUR)[:3]
    chart = (
        alt.Chart(pl.DataFrame(rows))  # ty: ignore[unresolved-attribute]
        .mark_bar(aria=False)
        .encode(
            x=alt.X("error:Q", title="Mean of reading minus median (points of capacity)"),
            y=alt.Y("system:N", title=None, sort=domain, axis=alt.Axis(labelLimit=0)),
            color=alt.Color(
                "system:N",
                scale=alt.Scale(domain=domain, range=[SYSTEM_COLOUR[d] for d in domain]),
                legend=None,
            ),
        )
        .properties(width=PLOT_WIDTH, height=100)
    )
    return chart.facet(
        row=alt.Row("series:N", title=None, sort=list(SERIES_LABEL.values()))
    ).properties(
        title=alt.Title(
            "Error of the median when PV_Live's load factor is in its top decile",
            subtitle=[
                "Selection months, daylight half-hours; positive means the median is too low."
            ],
        )
    )


def smoothness_and_edges(*, checks: dict[str, Any]) -> alt.TopLevelMixin:
    """Return the smoothness of each model's median and its window-edge step excess."""
    rows = []
    for key, body in checks["smoothness"].items():
        scope, series, name = key.split("_", 2)
        if scope != "selection" or name not in {"C", "X", "S", "observed"}:
            continue
        label = "Readings" if name == "observed" else SYSTEM_LABEL[f"{name}_avg"]
        rows.append(
            {
                "series": SERIES_LABEL[int(series)],
                "system": label,
                "second_difference": body["mean_abs_second_difference"],
            }
        )
    domain = [*list(SYSTEM_COLOUR)[:3], "Readings"]
    colour = {**SYSTEM_COLOUR, "Readings": "#222222"}
    smooth = (
        alt.Chart(pl.DataFrame(rows))  # ty: ignore[unresolved-attribute]
        .mark_bar(aria=False)
        .encode(
            x=alt.X("second_difference:Q", title="Mean absolute second difference (points)"),
            y=alt.Y("system:N", title=None, sort=domain, axis=alt.Axis(labelLimit=0)),
            color=alt.Color(
                "system:N",
                scale=alt.Scale(domain=domain, range=[colour[d] for d in domain]),
                legend=None,
            ),
        )
        .properties(width=PLOT_WIDTH, height=110)
        .facet(row=alt.Row("series:N", title=None, sort=list(SERIES_LABEL.values())))
        .properties(
            title=alt.Title(
                "Smoothness of the median over daylight half-hours, leads up to 144 hours",
                subtitle=["Lower is smoother. The readings give the scale of real variation."],
            )
        )
    )
    edge_rows = [
        {
            "series": SERIES_LABEL[r["time_series_id"]],
            "system": "Readings"
            if r["model"] == "observed"
            else SYSTEM_LABEL.get(f"{r['model']}_avg", r["model"]),
            "excess": r["excess"],
        }
        for r in checks["edge"]["by_model"]
        if r["model"] in {"C", "X", "S", "observed"}
    ]
    edge = (
        alt.Chart(pl.DataFrame(edge_rows))  # ty: ignore[unresolved-attribute]
        .mark_bar(aria=False)
        .encode(
            x=alt.X("excess:Q", title="Window-edge step minus neighbouring steps (points)"),
            y=alt.Y("system:N", title=None, axis=alt.Axis(labelLimit=0)),
        )
        .properties(width=PLOT_WIDTH, height=110)
        .facet(row=alt.Row("series:N", title=None, sort=list(SERIES_LABEL.values())))
        .properties(title=alt.Title("Window-edge step statistic, selection months"))
    )
    return alt.vconcat(smooth, edge, spacing=30)


def run(*, args: argparse.Namespace) -> None:
    """Draw and save every figure."""
    root = score.root()
    headline = json.loads((root / "scores" / "headline.json").read_text())
    checks = json.loads((root / "scores" / "checks.json").read_text())
    out: Path = args.out
    save(chart=headline_contrast(headline=headline), out=out, name="headline_contrast")
    save(chart=seed_pairs(headline=headline), out=out, name="seed_pairs")
    save(chart=crps_by_lead(headline=headline), out=out, name="crps_by_lead")
    save(chart=loss_histories(fold=args.loss_fold), out=out, name="loss_histories")
    save(chart=aux_loss_history(fold=args.loss_fold), out=out, name="aux_loss_history")
    save(chart=kg_distribution(), out=out, name="kg_distribution")
    save(chart=top_decile_error(checks=checks), out=out, name="top_decile_error")
    save(chart=smoothness_and_edges(checks=checks), out=out, name="smoothness_and_edges")
    score.check_roots()
    truth, capacity = score.truth_and_capacity()
    origins = {
        "Winter": datetime.fromisoformat(args.winter_origin).replace(hour=12, tzinfo=UTC),
        "Summer": datetime.fromisoformat(args.summer_origin).replace(hour=12, tzinfo=UTC),
    }
    for series in mine.SERIES:
        chart = forecast_examples(
            series=series, origins=origins, truth=truth, capacity=capacity[series]
        )
        save(chart=chart, out=out, name=f"forecast_examples_series_{series}")
    save(
        chart=clip_day(day=args.sunny_day, label="Sunny day", truth=truth, capacity=capacity[28]),
        out=out,
        name="sunny_day_clip_series_28",
    )
    save(
        chart=clip_day(day=args.cloudy_day, label="Cloudy day", truth=truth, capacity=capacity[28]),
        out=out,
        name="cloudy_day_series_28",
    )


def main() -> None:
    """Parse the arguments and draw the figures."""
    run(args=parse_args())


if __name__ == "__main__":
    main()
