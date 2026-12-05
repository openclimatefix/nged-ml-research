# ruff: noqa: E501
"""Experiment 757: the figures, as optimised SVG files (CPU, read only).

Run with `PYTHONPATH` holding every experiment folder (`source ml-experiments/00524*/env.sh`) and
with `E755_ROOT` set to this experiment's root and `E00740_ROOT` set to `<757 data>/K`. Reads
`<757 root>/scores/headline.json`, `shift/median_error.csv` (written by `e00757_report.py` and
`e00757_shift.py`), `inputs/constants.parquet`, the stored forecasts of the three models, the loss
histories of arm K, and the cleaned readings. Writes SVG charts into
`docs/ml-experiments/00757-gsp-constant-scaling-control-of-the-solar-column/` (or `--out`), each run
through `npx svgo@4 --multipass --precision=1 --final-newline`:

- `headline_contrast.svg`: K minus S1 and K minus SP with the interval that decides, both series;
- `seed_pairs.svg`: the 10 seed pairs of K minus S1, K minus SP, and SP minus S1, series 28;
- `crps_contrast_by_month.svg` and `crps_contrast_by_lead.svg`: the three contrasts by origin
  month and by lead band;
- `daytime_error.svg`: each arm's mean shift of the median from the control's in solar hours and in
  other hours, per series (rows from lead 0 to 5 days, lead 0 included);
- `constants.svg`: the fitted constant `c` of every fold, by series and stage, beside the two
  closed-form variants `c_u2` and `c_mean_r`;
- `forecast_examples_series_28.svg` and `forecast_examples_series_27.svg`: a day-ahead and a
  14-day forecast from a winter and a summer origin, with the medians of S1, SP, and K and the
  60% and 90% intervals of K;
- `loss_histories.svg`: the fine-tuning loss of arm K in one fold, one line per seed.

Series 27 and 28 are grid supply points (substations), not generators, so the charts name them and
put calendar dates on the axes. PV_Live is public data.

In smoke mode (`E757_SMOKE=1`) the figures read the smoke run's scores, use the validation dates of
`SMOKE_DATES`, and write into `<757 root>/figures/`, never into the docs folder.

Usage: python e00757_figures.py [--winter-origin 2026-01-14] [--summer-origin 2026-06-10]
    [--loss-fold 2026-03] [--out DIR]
"""

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final, cast

import altair as alt
import e00753_figures as f753  # ty: ignore[unresolved-import]
import e00753_score as s753  # ty: ignore[unresolved-import]
import e00755_scap_common as s755  # ty: ignore[unresolved-import]
import e00757_common as mine
import e00757_score as score
import polars as pl
from plotting import ocf_theme

PLOT_WIDTH: Final[int] = f753.PLOT_WIDTH
DOCS: Final[Path] = mine.CODE_DIR.parents[1] / "docs" / "ml-experiments" / mine.NAME
SERIES_LABEL: Final[dict[int, str]] = f753.SERIES_LABEL
LEAD_ORDER: Final[list[str]] = f753.LEAD_ORDER
SYSTEM_LABEL: Final[dict[str, str]] = {
    "S1": "S1 (control: experiment 753's arm S)",
    "SP": "SP (experiment 755's surrogate probe path)",
    "K": "K (constant-scaled solar column)",
}
SYSTEM_COLOUR: Final[dict[str, str]] = {
    "S1": "#666666",
    "SP": ocf_theme.DATA_BLUE,
    "K": ocf_theme.BRAND_ORANGE,
}
CONTRAST_LABEL: Final[dict[str, str]] = {
    "CK": "CK: K minus S1",
    "CKP": "CKP: K minus SP",
    "CP": "CP: SP minus S1",
}
CONTRAST_MODELS: Final[dict[str, tuple[str, str]]] = {
    "CK": ("K", "S1"),
    "CKP": ("K", "SP"),
    "CP": ("SP", "S1"),
}
CONTRAST_COLOUR: Final[dict[str, str]] = {
    "CK": ocf_theme.BRAND_ORANGE,
    "CKP": ocf_theme.DATA_DEEP_TEAL,
    "CP": ocf_theme.DATA_BLUE,
}
FULL_DATES: Final[dict[str, str]] = {"winter": "2026-01-14", "summer": "2026-06-10"}
"""The test-month dates of the examples (the origin days)."""
SMOKE_DATES: Final[dict[str, str]] = {"winter": "2024-12-04", "summer": "2025-05-21"}
"""Dates that the smoke run's validation forecasts hold."""
ROW_HEADER: Final[alt.Header] = alt.Header(
    labelAngle=0, labelOrient="top", labelAnchor="start", labelLimit=0, title=None
)
"""Row headers sit above their panel, horizontal, so they cannot collide with the y-axis title."""
EXAMPLE_CONTROL_COLOUR: Final[str] = "#9A9A9A"
"""The control's line in the forecast examples: mid-grey, so the black readings stand out."""


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    smoke = mine.is_smoke()
    dates = SMOKE_DATES if smoke else FULL_DATES
    parser.add_argument("--winter-origin", default=dates["winter"])
    parser.add_argument("--summer-origin", default=dates["summer"])
    parser.add_argument("--loss-fold", default=mine.SMOKE_MONTH if smoke else "2026-03")
    parser.add_argument(
        "--out", type=Path, default=mine.expected_root() / "figures" if smoke else DOCS
    )
    args = parser.parse_args()
    if smoke and args.out.resolve() == DOCS.resolve():
        msg = "smoke mode must not write into the docs folder"
        raise ValueError(msg)
    return args


def colour_scale(*, models: list[str], control_colour: str | None = None) -> alt.Scale:
    """Return the fixed colour scale of the named models."""
    names = [SYSTEM_LABEL[m] for m in models]
    colours = [
        control_colour if m == score.CONTROL and control_colour else SYSTEM_COLOUR[m]
        for m in models
    ]
    return alt.Scale(domain=names, range=colours)


def headline_contrast(*, headline: dict[str, Any]) -> alt.TopLevelMixin:
    """Return K minus S1 and K minus SP with their decision intervals, per series."""
    rows = [
        {
            "series": SERIES_LABEL[body["series"]],
            "contrast": CONTRAST_LABEL[name],
            "point": body["point"],
            "lower": body["lower"],
            "upper": body["upper"],
        }
        for name in ("CK", "CKP")
        for series in (28, 27)
        if (body := headline["primary"].get(f"{name}_{series}")) is not None
    ]
    order = [CONTRAST_LABEL["CK"], CONTRAST_LABEL["CKP"]]
    y = alt.Y("contrast:N", title=None, sort=order, axis=alt.Axis(labelLimit=0))
    panels = []
    for label in SERIES_LABEL.values():
        base = alt.Chart(pl.DataFrame([r for r in rows if r["series"] == label]))  # ty: ignore[unresolved-attribute]
        interval = base.mark_rule(strokeWidth=3, color=ocf_theme.BRAND_ORANGE, aria=False).encode(  # ty: ignore[unresolved-attribute]
            y=y,
            x=alt.X(
                "lower:Q",
                title="CRPS minus the comparison's (points of capacity; below 0 is better)",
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
        )
        size_row = pl.DataFrame(
            {"x": [headline["size_points"]], "contrast": [CONTRAST_LABEL["CK"]]}
        )
        size = (
            alt.Chart(size_row)  # ty: ignore[unresolved-attribute]
            .mark_tick(color="#666666", orient="vertical", size=34, thickness=2, aria=False)
            .encode(y=y, x="x:Q")
        )
        panels.append(
            alt.layer(interval, point, zero, size).properties(
                width=PLOT_WIDTH - 40, height=90, title=label
            )
        )
    return (
        alt.vconcat(*panels, spacing=25)
        .resolve_scale(x="shared")
        .properties(
            title=alt.Title(
                "CRPS of arm K's 10-seed average minus the comparison's",
                subtitle=[
                    "Dot: point estimate. Orange: interval with data and paired seed variance",
                    f"(family-wise, z = {headline['z']:.3f}). Solid rule: zero. Grey tick on the CK row: -0.05.",
                    "Primary rows: series 28 decides; series 27 is descriptive.",
                ],
            )
        )
    )


def seed_pairs(*, headline: dict[str, Any]) -> alt.TopLevelMixin:
    """Return the 10 seed pairs of each contrast at series 28."""
    rows = []
    for name, label in CONTRAST_LABEL.items():
        body = headline["primary"].get(f"{name}_28")
        if body is None:
            continue
        for seed, value in enumerate(body["seed_pairs"]):
            rows.append({"contrast": label, "seed": seed, "difference": value})
    base = alt.Chart(pl.DataFrame(rows))  # ty: ignore[unresolved-attribute]
    dots = base.mark_point(filled=True, size=60, aria=False).encode(  # ty: ignore[unresolved-attribute]
        x=alt.X("seed:O", title="Seed", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("difference:Q", title="CRPS difference, same seed (points)"),
        color=alt.Color(
            "contrast:N",
            scale=alt.Scale(
                domain=list(CONTRAST_LABEL.values()), range=list(CONTRAST_COLOUR.values())
            ),
            title=None,
            legend=alt.Legend(orient="top", labelLimit=0),
        ),
    )
    zero = (
        alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(color="#666666", aria=False).encode(y="y:Q")  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(dots, zero).properties(
        width=PLOT_WIDTH,
        height=230,
        title=alt.Title(
            "Series 28: each seed's CRPS difference between two models of the same seed",
            subtitle=["Primary rows, selection months. A dot below the rule is a gain."],
        ),
    )


def contrast_rows(*, rows: list[dict[str, Any]], group: str) -> list[dict[str, Any]]:
    """Return the three contrasts of the 10-seed averages per series and group value."""
    crps = {
        (r["time_series_id"], r[group], r["model"].removesuffix("_avg")): r["crps13"]
        for r in rows
        if r["model"].endswith("_avg") and r["model"].removesuffix("_avg") in SYSTEM_LABEL
    }
    out = []
    for (series, value, model), _ in sorted(crps.items()):
        if model != score.CONTROL:
            continue
        for name, (a, b) in CONTRAST_MODELS.items():
            if (series, value, a) in crps and (series, value, b) in crps:
                out.append(
                    {
                        "series": SERIES_LABEL[series],
                        "contrast": CONTRAST_LABEL[name],
                        group: value,
                        "difference": crps[series, value, a] - crps[series, value, b],
                    }
                )
    return out


def contrast_by_group(
    *, rows: list[dict[str, Any]], group: str, order: list[str], title: str, x_title: str
) -> alt.TopLevelMixin:
    """Return the three CRPS contrasts by a grouping column, per series."""
    chart = (
        alt.Chart(pl.DataFrame(contrast_rows(rows=rows, group=group)))  # ty: ignore[unresolved-attribute]
        .mark_line(point=True, aria=False)
        .encode(
            x=alt.X(f"{group}:N", sort=order, title=x_title, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("difference:Q", title="CRPS difference (points; below 0 is a gain)"),
            color=alt.Color(
                "contrast:N",
                scale=alt.Scale(
                    domain=list(CONTRAST_LABEL.values()), range=list(CONTRAST_COLOUR.values())
                ),
                title=None,
                legend=alt.Legend(orient="top", labelLimit=0),
            ),
        )
        .properties(width=PLOT_WIDTH, height=190)
    )
    return chart.facet(
        spacing=25,
        row=alt.Row("series:N", title=None, sort=list(SERIES_LABEL.values()), header=ROW_HEADER),
    ).properties(title=alt.Title(title))


def daytime_error() -> alt.TopLevelMixin:
    """Return each arm's mean shift of the median from the control's, by series and hour set."""
    table = pl.read_csv(mine.shift_dir() / "median_error.csv")
    hour_sets = (
        ("solar hours (09:00 to 15:30 UTC)", "solar_hours_mw"),
        ("other hours", "other_mw"),
    )
    arms = [m for m in score.MODELS if m != score.CONTROL]
    rows = [
        {
            "panel": f"{SERIES_LABEL[series]}, {hours}",
            "system": SYSTEM_LABEL[arm],
            "shift": r[column],
        }
        for series in (28, 27)
        for hours, column in hour_sets
        for arm in arms
        for r in table.filter(
            pl.col("series") == series, pl.col("model") == f"{arm} minus {score.CONTROL}"
        ).iter_rows(named=True)
    ]
    panels = [f"{SERIES_LABEL[series]}, {hours}" for series in (28, 27) for hours, _ in hour_sets]
    chart = (
        alt.Chart(pl.DataFrame(rows))  # ty: ignore[unresolved-attribute]
        .mark_bar(aria=False)
        .encode(
            y=alt.Y(
                "system:N",
                title=None,
                sort=[SYSTEM_LABEL[m] for m in arms],
                axis=alt.Axis(labelLimit=0),
            ),
            x=alt.X("shift:Q", title="Mean median forecast of the arm minus the control's (MW)"),
            color=alt.Color("system:N", scale=colour_scale(models=arms), legend=None),
        )
        .properties(width=PLOT_WIDTH - 270, height=50)
    )
    return chart.facet(
        spacing=20, row=alt.Row("panel:N", title=None, sort=panels, header=ROW_HEADER)
    ).properties(
        title=alt.Title(
            "Shift of each arm's median forecast from the control's",
            subtitle=[
                "Rows at leads from 0 to 5 days (lead 0 included), selection months.",
                "A negative value means the arm's median is below the control's.",
            ],
        )
    )


def constants_chart() -> alt.TopLevelMixin:
    """Return arm K's constant of every fold, by series and stage, beside the two closed-form variants."""
    frame = pl.read_parquet(mine.constants_file())
    rows = []
    for r in frame.iter_rows(named=True):
        for kind, column in (
            ("c (fitted by the plan's rule)", "c"),
            ("c_u2 (weights by u squared)", "c_u2"),
            ("c_mean_r (mean ratio)", "c_mean_r"),
        ):
            rows.append(
                {
                    "panel": f"{SERIES_LABEL[r['series']]}, "
                    + ("step 2" if r["stage"] == "step2" else "fine-tune"),
                    "fold": r["month"],
                    "kind": kind,
                    "value": r[column],
                }
            )
    chart = (
        alt.Chart(pl.DataFrame(rows))  # ty: ignore[unresolved-attribute]
        .mark_point(filled=True, size=55, aria=False)
        .encode(
            x=alt.X("fold:N", title="Fold (origin month)", axis=alt.Axis(labelAngle=-60)),
            y=alt.Y("value:Q", title="Constant", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(
                    domain=[
                        "c (fitted by the plan's rule)",
                        "c_u2 (weights by u squared)",
                        "c_mean_r (mean ratio)",
                    ],
                    range=[ocf_theme.BRAND_ORANGE, "#B0B0B0", "#888888"],
                ),
                title=None,
                legend=alt.Legend(orient="top", labelLimit=0),
            ),
            opacity=alt.condition(
                alt.datum.kind == "c (fitted by the plan's rule)", alt.value(1.0), alt.value(0.6)
            ),
        )
        .properties(width=PLOT_WIDTH - 40, height=100)
    )
    panels = [
        f"{SERIES_LABEL[series]}, {stage}"
        for series in (28, 27)
        for stage in ("step 2", "fine-tune")
    ]
    return chart.facet(
        spacing=20, row=alt.Row("panel:N", title=None, sort=panels, header=ROW_HEADER)
    ).properties(title=alt.Title("Constant that scales the solar columns of arm K's training rows"))


def read_day(*, model: str, series: int, origin: datetime, capacity: float) -> pl.DataFrame:
    """Return one origin's seed-average quantiles of one model, in MW."""
    month = mine.SMOKE_MONTH if mine.is_smoke() else origin.strftime("%Y-%m")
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
    series: int,
    origin: datetime,
    days: int,
    title: str,
    truth: pl.DataFrame,
    capacity: float,
) -> alt.LayerChart:
    """Return one panel of the first `days` days: three medians, K's two bands, and the readings."""
    medians, bands = [], None
    for model in score.MODELS:
        day = read_day(model=model, series=series, origin=origin, capacity=capacity)
        day = day.filter(pl.col("valid_time") < origin + timedelta(days=days))
        if days > 2:
            day = day.filter(pl.col("valid_time").dt.minute() == 0)
        medians.append(day.select("valid_time", "q50", system=pl.lit(SYSTEM_LABEL[model])))
        if model == "K":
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
        .mark_area(color=ocf_theme.BRAND_ORANGE, opacity=0.12, aria=False)
        .encode(x=x, y=alt.Y("q05:Q", title="MW"), y2="q95:Q")
    )
    band60 = (
        alt.Chart(bands)  # ty: ignore[unresolved-attribute]
        .mark_area(color=ocf_theme.BRAND_ORANGE, opacity=0.2, aria=False)
        .encode(x=x, y="q20:Q", y2="q80:Q")
    )
    lines = (
        alt.Chart(pl.concat(medians))  # ty: ignore[unresolved-attribute]
        .mark_line(strokeWidth=1.4, aria=False)
        .encode(
            x=x,
            y="q50:Q",
            color=alt.Color(
                "system:N",
                scale=colour_scale(
                    models=list(score.MODELS), control_colour=EXAMPLE_CONTROL_COLOUR
                ),
                title=None,
                legend=alt.Legend(orient="top", columns=1, labelLimit=0),
            ),
        )
    )
    obs = (
        alt.Chart(readings)  # ty: ignore[unresolved-attribute]
        .mark_line(color="#111111", strokeWidth=1.6, aria=False)
        .encode(x=x, y="power:Q")
    )
    layered = alt.layer(band90, band60, lines, obs).properties(
        width=PLOT_WIDTH, height=130, title=title
    )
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
                "Black: cleaned readings. Lines: medians of the 10-seed quantile average.",
                "Orange shade: arm K's 20% to 80% (darker) and 5% to 95% (lighter) quantiles.",
            ],
        )
    )


def loss_histories(*, fold: str) -> alt.TopLevelMixin:
    """Return arm K's fine-tuning loss in one fold, one line per seed."""
    rows = []
    folder = s755.work_dir(arm="K") / "loss_history" / "finetune"
    for seed in score.active_seeds():
        body = json.loads((folder / f"{fold}_s{seed}.json").read_text())
        for e in body["epochs"]:
            for kind, key in (("Training", "train"), ("Validation", "val")):
                rows.append({"seed": seed, "epoch": e["epoch"], "kind": kind, "loss": e[key]})
    return (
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
        .properties(
            width=PLOT_WIDTH,
            height=200,
            title=alt.Title(f"Arm K's fine-tuning loss in the {fold} fold, one line per seed"),
        )
    )


def run(*, args: argparse.Namespace) -> None:
    """Draw and save every figure."""
    mine.bind_root(arm="K")
    headline = json.loads((mine.scores_dir() / "headline.json").read_text())
    out: Path = args.out
    if mine.is_smoke():
        out.mkdir(parents=True, exist_ok=True)
    f753.save(chart=headline_contrast(headline=headline), out=out, name="headline_contrast")
    f753.save(chart=seed_pairs(headline=headline), out=out, name="seed_pairs")
    f753.save(
        chart=contrast_by_group(
            rows=headline["by_month"],
            group="month",
            order=sorted({r["month"] for r in headline["by_month"]}),
            title="CRPS contrasts by origin month (all leads)",
            x_title="Origin month",
        ),
        out=out,
        name="crps_contrast_by_month",
    )
    f753.save(
        chart=contrast_by_group(
            rows=headline["by_lead_band"],
            group="lead_band",
            order=LEAD_ORDER,
            title="CRPS contrasts by lead band",
            x_title="Lead from the 12:00 UTC origin",
        ),
        out=out,
        name="crps_contrast_by_lead",
    )
    f753.save(chart=daytime_error(), out=out, name="daytime_error")
    f753.save(chart=constants_chart(), out=out, name="constants")
    f753.save(chart=loss_histories(fold=args.loss_fold), out=out, name="loss_histories")
    score.check_roots()
    truth, capacity = s753.truth_and_capacity()
    origins = {
        "Winter": datetime.fromisoformat(args.winter_origin).replace(hour=12, tzinfo=UTC),
        "Summer": datetime.fromisoformat(args.summer_origin).replace(hour=12, tzinfo=UTC),
    }
    for series in mine.SERIES:
        chart = forecast_examples(
            series=series, origins=origins, truth=truth, capacity=capacity[series]
        )
        f753.save(chart=chart, out=out, name=f"forecast_examples_series_{series}")


def main() -> None:
    """Parse the arguments and draw the figures."""
    run(args=parse_args())


if __name__ == "__main__":
    main()
