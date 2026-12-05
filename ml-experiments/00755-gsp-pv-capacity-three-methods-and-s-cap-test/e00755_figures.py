# ruff: noqa: E501
"""Experiment 755: the S-cap figures, as optimised SVG files (CPU, read only).

Run with `PYTHONPATH` holding every experiment folder (`source ml-experiments/00524*/env.sh`) and
with `E00740_ROOT` set to `<755 data>/S1`. Reads `<755 root>/scores/headline.json` and
`scores/checks.json` (written by `e00755_report.py` and `e00755_checks.py`), the stored forecasts
of the control and the arms, the loss histories, and the cleaned readings. Writes SVG charts into
`docs/ml-experiments/00755-gsp-pv-capacity-three-methods-and-s-cap-test/` (or `--out`), each run
through `npx svgo@4 --multipass --precision=1 --final-newline`:

- `headline_contrast.svg`: each contrast (arm minus the control) with the interval that decides;
- `seed_pairs.svg`: the 10 seed pairs of each contrast, series 28;
- `crps_by_lead.svg`: the CRPS by lead band of the control and every arm;
- `crps_by_month.svg`: the CRPS by origin-month block of the control and every arm;
- `top_decile_error.svg`: the mean reading minus median in the top decile of PV_Live's load factor;
- `forecast_examples_series_28.svg` and `forecast_examples_series_27.svg`: a day-ahead and a
  14-day forecast from a winter and a summer origin, with the medians of the control and every arm;
- `sunny_day_series_28.svg` and `cloudy_day_series_28.svg`: the day-ahead forecasts of one sunny
  and one cloudy day;
- `loss_histories.svg`: the fine-tuning loss of every arm in one fold, one line per seed;
- `kg_by_arm.svg`: the median fitted clip level `k_g` of each arm's fine-tuned networks.

Series 27 and 28 are grid supply points (substations), not generators, so the charts name them and
put calendar dates on the axes. PV_Live is public data. The charts draw no injected-farm series: the
capacity-phase charts that use farms are in `e00755_capacity_figures.py`.

In smoke mode (`E755_SMOKE=1`) the figures read the smoke run's scores, use the validation dates of
`SMOKE_DATES`, and write into `<755 root>/figures/`, never into the docs folder.

Usage: python e00755_figures.py [--winter-origin 2026-01-14] [--summer-origin 2026-06-10]
    [--sunny-day 2026-06-10] [--cloudy-day 2026-05-12] [--loss-fold 2026-03] [--out DIR]
"""

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final, cast

import altair as alt
import e00753_figures as f753  # ty: ignore[unresolved-import]
import e00753_score as s753  # ty: ignore[unresolved-import]
import e00755_common as common755
import e00755_scap_common as mine
import e00755_score as score
import polars as pl
from plotting import ocf_theme

WIDTH: Final[int] = f753.WIDTH
PLOT_WIDTH: Final[int] = f753.PLOT_WIDTH
DOCS: Final[Path] = mine.CODE_DIR.parents[1] / "docs" / "ml-experiments" / mine.NAME
SERIES_LABEL: Final[dict[int, str]] = f753.SERIES_LABEL
LEAD_ORDER: Final[list[str]] = f753.LEAD_ORDER
SYSTEM_LABEL: Final[dict[str, str]] = {
    "C": "Control (experiment 753's arm S)",
    "SP": "SP (surrogate probe path)",
    "SV": "SV (convex fit path)",
    "SL": "SL (PV_Live path)",
    "SQ": "SQ (PV_Live path, 12 months stale)",
}
SYSTEM_COLOUR: Final[dict[str, str]] = {
    "C": "#666666",
    "SP": ocf_theme.DATA_BLUE,
    "SV": ocf_theme.BRAND_ORANGE,
    "SL": ocf_theme.DATA_DEEP_TEAL,
    "SQ": ocf_theme.DATA_PURPLE,
}
ARM_LABEL: Final[dict[str, str]] = {
    "SP": "CP: SP minus control",
    "SV": "CV: SV minus control",
    "SL": "CL: SL minus control",
}
FULL_DATES: Final[dict[str, str]] = {
    "winter": "2026-01-14",
    "summer": "2026-06-10",
    "sunny": "2026-06-10",
    "cloudy": "2026-05-12",
}
"""The test-month dates of the examples (the origin days)."""
SMOKE_DATES: Final[dict[str, str]] = {
    "winter": "2024-12-04",
    "summer": "2025-05-21",
    "sunny": "2025-05-22",
    "cloudy": "2025-05-20",
}
"""Dates that the smoke run's validation forecasts hold."""


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    smoke = mine.is_smoke()
    dates = SMOKE_DATES if smoke else FULL_DATES
    parser.add_argument("--winter-origin", default=dates["winter"])
    parser.add_argument("--summer-origin", default=dates["summer"])
    parser.add_argument("--sunny-day", default=dates["sunny"])
    parser.add_argument("--cloudy-day", default=dates["cloudy"])
    parser.add_argument("--loss-fold", default=score.SMOKE_MONTH if smoke else "2026-03")
    parser.add_argument("--out", type=Path, default=mine.top_root() / "figures" if smoke else DOCS)
    args = parser.parse_args()
    if smoke and args.out.resolve() == DOCS.resolve():
        msg = "smoke mode must not write into the docs folder"
        raise ValueError(msg)
    return args


ROW_HEADER: Final[alt.Header] = alt.Header(
    labelAngle=0, labelOrient="top", labelAnchor="start", labelLimit=0, title=None
)
"""Row headers sit above their panel, horizontal, so they cannot collide with the y-axis title."""
EXAMPLE_CONTROL_COLOUR: Final[str] = "#9A9A9A"
"""The control's line in the forecast examples: mid-grey, so the black readings stand out."""
NARROW_PLOT_WIDTH: Final[int] = PLOT_WIDTH - 150
"""The plot width of charts whose row labels name a whole system."""


def colour_scale(*, models: list[str], control_colour: str | None = None) -> alt.Scale:
    """Return the fixed colour scale of the named models."""
    names = [SYSTEM_LABEL[m] for m in models]
    colours = [
        control_colour if m == mine.CONTROL and control_colour else SYSTEM_COLOUR[m] for m in models
    ]
    return alt.Scale(domain=names, range=colours)


def headline_contrast(*, headline: dict[str, Any]) -> alt.TopLevelMixin:
    """Return each contrast with its decision interval, per series."""
    rows = [
        {
            "series": SERIES_LABEL[body["series"]],
            "arm": ARM_LABEL[body["arm"]],
            "point": body["point"],
            "lower": body["lower"],
            "upper": body["upper"],
        }
        for body in headline["primary"].values()
    ]
    order = [ARM_LABEL[a] for a in ARM_LABEL if a in headline["arms"]]
    y = alt.Y("arm:N", title=None, sort=order)
    panels = []
    for label in SERIES_LABEL.values():
        base = alt.Chart(pl.DataFrame([r for r in rows if r["series"] == label]))  # ty: ignore[unresolved-attribute]
        interval = base.mark_rule(strokeWidth=3, color=ocf_theme.BRAND_ORANGE, aria=False).encode(  # ty: ignore[unresolved-attribute]
            y=y,
            x=alt.X(
                "lower:Q", title="CRPS minus the control's (points of capacity; below 0 is better)"
            ),
            x2="upper:Q",
        )
        point = base.mark_point(filled=True, size=80, color="#222222", aria=False).encode(  # ty: ignore[unresolved-attribute]
            y=y, x="point:Q"
        )
        zero = (
            alt.Chart(pl.DataFrame({"x": [0.0]}))  # ty: ignore[unresolved-attribute]
            .mark_rule(color="#666666", aria=False)
            .encode(x="x:Q")
        )  # ty: ignore[unresolved-attribute]
        size = (
            alt.Chart(pl.DataFrame({"x": [headline["size_points"]]}))  # ty: ignore[unresolved-attribute]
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
                "CRPS of each S-cap arm's 10-seed average minus the control's",
                subtitle=[
                    "Dot: point estimate. Orange: interval with data and paired seed variance",
                    f"(family-wise, z = {headline['z']:.3f}). Solid rule: zero. Dashed rule: the predicted -0.05.",
                    "Primary rows: series 28 decides; series 27 is descriptive.",
                ],
            )
        )
    )


def seed_pairs(*, headline: dict[str, Any]) -> alt.TopLevelMixin:
    """Return the 10 seed pairs of each contrast at series 28."""
    rows = []
    for arm in ARM_LABEL:
        body = headline["primary"].get(f"{arm}_28")
        if body is None:
            continue
        for seed, value in enumerate(body["seed_pairs"]):
            rows.append({"arm": ARM_LABEL[arm], "seed": seed, "difference": value, "key": arm})
    base = alt.Chart(pl.DataFrame(rows))  # ty: ignore[unresolved-attribute]
    dots = base.mark_point(filled=True, size=60, aria=False).encode(  # ty: ignore[unresolved-attribute]
        x=alt.X("seed:O", title="Seed", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("difference:Q", title="CRPS minus the control's, same seed (points)"),
        color=alt.Color(
            "arm:N",
            scale=alt.Scale(
                domain=[ARM_LABEL[a] for a in ARM_LABEL],
                range=[SYSTEM_COLOUR[a] for a in ARM_LABEL],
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


def by_group_chart(
    *, rows: list[dict[str, Any]], group: str, order: list[str], title: str, x_title: str
) -> alt.TopLevelMixin:
    """Return the CRPS of the control and every arm by a grouping column, per series."""
    models = [m for m in SYSTEM_LABEL if f"{m}_avg" in {r["model"] for r in rows}]
    data = [
        {
            "series": SERIES_LABEL[r["time_series_id"]],
            "system": SYSTEM_LABEL[r["model"].removesuffix("_avg")],
            group: r[group],
            "crps": r["crps13"],
        }
        for r in rows
        if r["model"].removesuffix("_avg") in SYSTEM_LABEL and r["model"].endswith("_avg")
    ]
    chart = (
        alt.Chart(pl.DataFrame(data))  # ty: ignore[unresolved-attribute]
        .mark_line(point=True, aria=False)
        .encode(
            x=alt.X(f"{group}:N", sort=order, title=x_title, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("crps:Q", title="CRPS (points of capacity; lower is better)"),
            color=alt.Color(
                "system:N",
                scale=colour_scale(models=models),
                title=None,
                legend=alt.Legend(orient="top", columns=2, labelLimit=0),
            ),
        )
        .properties(width=PLOT_WIDTH, height=190)
    )
    return chart.facet(
        spacing=25,
        row=alt.Row("series:N", title=None, sort=list(SERIES_LABEL.values()), header=ROW_HEADER),
    ).properties(title=alt.Title(title))


def read_day(*, model: str, series: int, origin: datetime, capacity: float) -> pl.DataFrame:
    """Return one origin's seed-average quantiles of one model, in MW."""
    month = score.SMOKE_MONTH if mine.is_smoke() else origin.strftime("%Y-%m")
    quantiles = ["q05", "q20", "q50", "q80", "q95"]
    frames = [
        s753.read_window(path=score.model_dir(model=model) / f"{month}_s{seed}.parquet").filter(
            pl.col("time_series_id") == series, pl.col("power_fcst_init_time") == origin
        )
        for seed in score.active_seeds()
    ]
    return (
        pl.concat(frames)
        .group_by("valid_time")
        .agg(pl.col(*quantiles).mean())
        .sort("valid_time")
        .with_columns(pl.col(*quantiles) * capacity)
    )


def example_panel(
    *,
    models: list[str],
    series: int,
    origin: datetime,
    days: int,
    title: str,
    truth: pl.DataFrame,
    capacity: float,
) -> alt.LayerChart:
    """Return one panel of the first `days` days of the models' medians against the readings."""
    medians, bands = [], None
    for model in models:
        day = read_day(model=model, series=series, origin=origin, capacity=capacity)
        day = day.filter(pl.col("valid_time") < origin + timedelta(days=days))
        if days > 2:
            day = day.filter(pl.col("valid_time").dt.minute() == 0)
        medians.append(day.select("valid_time", "q50", system=pl.lit(SYSTEM_LABEL[model])))
        if model == mine.CONTROL:
            bands = day
    readings = f753.readings_between(
        truth=truth,
        series=series,
        start=origin,
        end=origin + timedelta(days=days),
        capacity=capacity,
    )
    axis = (
        alt.Axis(
            format="%a %d %b %H:%M",
            values=[int((origin + timedelta(hours=h)).timestamp() * 1000) for h in (0, 12, 24)],
            labelAngle=0,
        )
        if days <= 2
        else alt.Axis(format="%a %d %b", tickCount={"interval": "day", "step": 2}, labelAngle=0)
    )
    x = alt.X("valid_time:T", title=None, axis=axis)
    band90 = (
        alt.Chart(bands)  # ty: ignore[unresolved-attribute]
        .mark_area(color="#666666", opacity=0.15, aria=False)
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
                scale=colour_scale(models=models, control_colour=EXAMPLE_CONTROL_COLOUR),
                title=None,
                legend=alt.Legend(orient="top", columns=2, labelLimit=0),
            ),
        )
    )
    obs = (
        alt.Chart(readings)  # ty: ignore[unresolved-attribute]
        .mark_line(color="#111111", strokeWidth=1.6, aria=False)
        .encode(x=x, y="power:Q")
    )
    layered = alt.layer(band90, lines, obs).properties(width=PLOT_WIDTH, height=130, title=title)
    return cast("alt.LayerChart", layered)


def forecast_examples(
    *,
    models: list[str],
    series: int,
    origins: dict[str, datetime],
    truth: pl.DataFrame,
    capacity: float,
) -> alt.TopLevelMixin:
    """Return a day-ahead and a 14-day panel from each origin, for one series."""
    panels = []
    for season, origin in origins.items():
        stamp = origin.strftime("%d %B %Y")
        for days, label in ((1, "first day"), (14, "all 14 days")):
            panels.append(
                example_panel(
                    models=models,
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
                "Black: cleaned readings. Grey and coloured lines: medians of the 10-seed quantile average.",
                "Grey shade: 5% to 95% quantiles of the control.",
            ],
        )
    )


def day_ahead(
    *, models: list[str], day: str, label: str, truth: pl.DataFrame, capacity: float
) -> alt.TopLevelMixin:
    """Return the day-ahead forecasts of one origin day at series 28."""
    origin = datetime.fromisoformat(day).replace(hour=12, tzinfo=UTC)
    return example_panel(
        models=models,
        series=28,
        origin=origin,
        days=1,
        title=f"{label}: first day from 12:00 UTC on {origin:%d %B %Y}",
        truth=truth,
        capacity=capacity,
    )


def loss_histories(*, fold: str, arms: list[str]) -> alt.TopLevelMixin:
    """Return the fine-tuning loss of every arm in one fold, one line per seed."""
    rows = []
    for arm in arms:
        folder = mine.work_dir(arm=arm) / "loss_history" / "finetune"
        for seed in score.active_seeds():
            body = json.loads((folder / f"{fold}_s{seed}.json").read_text())
            for e in body["epochs"]:
                for kind, key in (("Training", "train"), ("Validation", "val")):
                    rows.append(
                        {
                            "arm": SYSTEM_LABEL[arm],
                            "seed": seed,
                            "epoch": e["epoch"],
                            "kind": kind,
                            "loss": e[key],
                        }
                    )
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
        .properties(width=PLOT_WIDTH, height=160)
    )
    return chart.facet(row=alt.Row("arm:N", title=None, header=ROW_HEADER)).properties(
        title=alt.Title(f"Fine-tuning loss of the {fold} fold, one line per seed (10 seeds)")
    )


def top_decile_error(*, checks: dict[str, Any]) -> alt.TopLevelMixin:
    """Return the mean reading minus median in the top decile of PV_Live's load factor."""
    rows = []
    for series, body in checks["top_decile"].items():
        for model, values in body["models"].items():
            rows.append(
                {
                    "series": SERIES_LABEL[int(series)],
                    "system": SYSTEM_LABEL[model],
                    "error": values["mean_reading_minus_median_points"],
                    "model": model,
                }
            )
    models = [m for m in SYSTEM_LABEL if m in {r["model"] for r in rows}]
    chart = (
        alt.Chart(pl.DataFrame(rows))  # ty: ignore[unresolved-attribute]
        .mark_bar(aria=False)
        .encode(
            y=alt.Y(
                "system:N",
                title=None,
                sort=[SYSTEM_LABEL[m] for m in models],
                axis=alt.Axis(labelLimit=0),
            ),
            x=alt.X("error:Q", title="Mean reading minus median (points of capacity)"),
            color=alt.Color("system:N", scale=colour_scale(models=models), legend=None),
        )
        .properties(width=NARROW_PLOT_WIDTH, height=120)
    )
    return chart.facet(
        spacing=20,
        row=alt.Row("series:N", title=None, sort=list(SERIES_LABEL.values()), header=ROW_HEADER),
    ).properties(
        title=alt.Title(
            "Top decile of PV_Live's load factor: the error of the median",
            subtitle=["Selection months, daylight rows. A positive value means the median is low."],
        )
    )


def kg_by_arm(*, checks: dict[str, Any]) -> alt.TopLevelMixin:
    """Return the median fitted clip level of each arm's fine-tuned networks, per site."""
    site_label = {site: SERIES_LABEL[series] for series, site in common755.SITE_OF_SERIES.items()}
    rows = []
    for arm, body in checks["kg"].items():
        stage = body["by_stage"].get("finetune", {})
        for site, values in stage.items():
            rows.append(
                {
                    "arm": SYSTEM_LABEL[arm],
                    "site": site_label[site],
                    "median": values["median"],
                    "low": values["min"],
                    "high": values["max"],
                }
            )
    base = alt.Chart(pl.DataFrame(rows))  # ty: ignore[unresolved-attribute]
    y = alt.Y("arm:N", title=None, axis=alt.Axis(labelLimit=0))
    spread = base.mark_rule(strokeWidth=3, color=ocf_theme.BRAND_ORANGE, aria=False).encode(  # ty: ignore[unresolved-attribute]
        y=y,
        x=alt.X(
            "low:Q",
            title="Fitted clip level k_g (load-factor units)",
            scale=alt.Scale(domain=[0.75, 0.95], nice=False),
            axis=alt.Axis(values=[0.75, 0.8, 0.85, 0.9, 0.95]),
        ),
        x2="high:Q",
    )
    dots = base.mark_point(filled=True, size=70, color="#222222", aria=False).encode(  # ty: ignore[unresolved-attribute]
        y=y, x="median:Q"
    )
    return (
        alt.layer(spread, dots)
        .properties(width=NARROW_PLOT_WIDTH, height=110)
        .facet(
            row=alt.Row("site:N", title=None, sort=list(SERIES_LABEL.values()), header=ROW_HEADER)
        )
        .properties(
            title=alt.Title(
                "Fitted clip level k_g of each arm's fine-tuned networks",
                subtitle=["Dot: median over folds and seeds. Bar: minimum to maximum."],
            )
        )
    )


def run(*, args: argparse.Namespace) -> None:
    """Draw and save every figure."""
    mine.bind_753_root()
    root = mine.top_root()
    headline = json.loads((root / "scores" / "headline.json").read_text())
    checks = json.loads((root / "scores" / "checks.json").read_text())
    out: Path = args.out
    arms: list[str] = headline["arms"]
    models = [mine.CONTROL, *arms]
    f753.save(chart=headline_contrast(headline=headline), out=out, name="headline_contrast")
    f753.save(chart=seed_pairs(headline=headline), out=out, name="seed_pairs")
    f753.save(
        chart=by_group_chart(
            rows=headline["by_lead_band"],
            group="lead_band",
            order=LEAD_ORDER,
            title="CRPS over NGED's 13 delivery levels by lead band",
            x_title="Lead from the 12:00 UTC origin",
        ),
        out=out,
        name="crps_by_lead",
    )
    f753.save(
        chart=by_group_chart(
            rows=headline["by_month"],
            group="month",
            order=sorted({r["month"] for r in headline["by_month"]}),
            title="CRPS over NGED's 13 delivery levels by origin month (all leads)",
            x_title="Origin month",
        ),
        out=out,
        name="crps_by_month",
    )
    f753.save(chart=top_decile_error(checks=checks), out=out, name="top_decile_error")
    f753.save(chart=kg_by_arm(checks=checks), out=out, name="kg_by_arm")
    f753.save(chart=loss_histories(fold=args.loss_fold, arms=arms), out=out, name="loss_histories")
    score.check_roots()
    truth, capacity = s753.truth_and_capacity()
    origins = {
        "Winter": datetime.fromisoformat(args.winter_origin).replace(hour=12, tzinfo=UTC),
        "Summer": datetime.fromisoformat(args.summer_origin).replace(hour=12, tzinfo=UTC),
    }
    for series in mine.SERIES:
        chart = forecast_examples(
            models=models, series=series, origins=origins, truth=truth, capacity=capacity[series]
        )
        f753.save(chart=chart, out=out, name=f"forecast_examples_series_{series}")
    for key, label in (("sunny", "Sunny day"), ("cloudy", "Cloudy day")):
        chart = day_ahead(
            models=models,
            day=getattr(args, f"{key}_day"),
            label=label,
            truth=truth,
            capacity=capacity[28],
        )
        f753.save(chart=chart, out=out, name=f"{key}_day_series_28")


def main() -> None:
    """Parse the arguments and draw the figures."""
    run(args=parse_args())


if __name__ == "__main__":
    main()
