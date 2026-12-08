"""Experiment 750: the write-up's figures, as optimised SVG files (CPU, read only).

Reads `$ROOT/scores/headline.json` (written by `e00750_report.py`), the stored forecasts of every
seed, the saved loss histories, and the cleaned readings, where `$ROOT` is `E750_ROOT` or the data
folder. Writes SVG charts into `docs/ml-experiments/00750-gsp-lag-network-ten-seeds/` (or `--out`),
each run through `npx svgo@4 --multipass --precision=1 --final-newline`:

- `seed_count_curve.svg`: the CRPS of the average of 1, 2, 3, 5, and 10 seeds, per grid supply
  point, with the month-block 95% intervals of `studies.bootstrap`;
- `seed_count_gain.svg`: the same curve as a paired difference from the 10-seed average, whose
  month-block interval is far narrower than the absolute one because every average shares each
  month's weather;
- `crps_per_seed.svg`: the CRPS of each single seed, of the production 2-seed average (seeds 0 and
  1), and of the 10-seed average;
- `loss_histories.svg`: training and validation loss against epoch of every seed in one fold;
- `forecast_examples_series_28.svg` and `forecast_examples_series_27.svg`: for each grid supply
  point, a day-ahead and a 14-day forecast from a winter origin and a summer origin of the selection
  months, with the 10-seed median and its bands, the 10 single seeds' medians in thin grey, and the
  cleaned readings;
- `crps_by_lead.svg`: the CRPS by lead band of the 10-seed average, the 2-seed average,
  climatology, and the manual heuristic.

Series 27 and 28 are grid supply points (substations), not generators, so the charts name them and
put calendar dates on the axes.

Usage: python e00750_figures.py [--scope selection|all] [--winter-origin 2026-01-14]
    [--summer-origin 2026-06-10] [--loss-fold 2026-03] [--out DIR]
"""

import argparse
import json
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final, cast

import altair as alt
import e00750_common as mine
import e00750_score as score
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
SYSTEMS: Final[dict[str, str]] = {
    "10-seed average": ocf_theme.BRAND_ORANGE,
    "2-seed average": ocf_theme.DATA_BLUE,
    "Climatology": ocf_theme.DATA_GREEN,
    "Manual heuristic": ocf_theme.DATA_PURPLE,
}
MODEL_LABEL: Final[dict[str, str]] = {
    "avg_all": "10-seed average",
    "avg01": "2-seed average",
    "climatology": "Climatology",
    "manual_heuristic": "Manual heuristic",
}
LEAD_ORDER: Final[list[str]] = [f"days {a} to {b}" for a, b in score.LEAD_BANDS_DAYS]
SCOPE_NOTE: Final[dict[str, str]] = {
    "selection": "Valid times before 2026-07-01 (the rows that decide the verdict).",
    "all": "All 12 monthly folds, 2025-11 to 2026-10 (descriptive).",
}
GREY: Final[str] = "#9A9A9A"


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("selection", "all"), default="selection")
    parser.add_argument("--winter-origin", default="2026-01-14")
    parser.add_argument("--summer-origin", default="2026-06-10")
    parser.add_argument("--loss-fold", default="2026-03")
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


def curve_frame(*, headline: dict[str, Any], scope: str) -> pl.DataFrame:
    """Return the seed-count curve of every series as one frame."""
    rows = []
    for series, block in headline["scope"][scope]["series"].items():
        for k, row in block["curve"]["by_k"].items():
            rows.append({"series": SERIES_LABEL[int(series)], "k": int(k), **row})
    return pl.DataFrame(rows, infer_schema_length=None)


def seed_count_curve(*, headline: dict[str, Any], scope: str) -> alt.TopLevelMixin:
    """Return the CRPS of the k-seed average against k, per series, with 95% intervals."""
    data = curve_frame(headline=headline, scope=scope)
    x = alt.X("k:O", title="Seeds averaged", axis=alt.Axis(labelAngle=0))
    base = alt.Chart()  # ty: ignore[missing-attribute]
    band = base.mark_area(color=ocf_theme.BRAND_ORANGE, opacity=0.2, aria=False).encode(  # ty: ignore[missing-attribute]
        x=x,
        y=alt.Y(
            "lower_95:Q",
            title="CRPS (points of capacity; lower is better)",
            scale=alt.Scale(zero=False),
        ),
        y2="upper_95:Q",
    )
    line = base.mark_line(  # ty: ignore[missing-attribute]
        point=alt.OverlayMarkDef(color=ocf_theme.BRAND_ORANGE),
        color=ocf_theme.BRAND_ORANGE,
        aria=False,
    ).encode(x=x, y="crps:Q")
    layered = alt.layer(band, line, data=data).properties(width=PLOT_WIDTH, height=190)
    return (
        layered.facet(row=alt.Row("series:N", title=None, sort=list(SERIES_LABEL.values())))
        .resolve_scale(y="independent")
        .properties(  # ty: ignore[missing-union-attribute]
            title=alt.Title(
                "CRPS of the average of 1, 2, 3, 5, and 10 seeds",
                subtitle=[
                    "Line: mean over every combination of that many seeds of the average's CRPS.",
                    "Shade: 95% interval from resampling whole origin months and a seed.",
                    SCOPE_NOTE[scope],
                ],
            )
        )
    )


def seed_count_gain(*, headline: dict[str, Any], scope: str) -> alt.TopLevelMixin:
    """Return the CRPS of the k-seed average minus the 10-seed average, with paired intervals."""
    data = curve_frame(headline=headline, scope=scope)
    x = alt.X("k:O", title="Seeds averaged", axis=alt.Axis(labelAngle=0))
    base = alt.Chart()  # ty: ignore[missing-attribute]
    band = base.mark_area(color=ocf_theme.BRAND_ORANGE, opacity=0.2, aria=False).encode(  # ty: ignore[missing-attribute]
        x=x,
        y=alt.Y("minus_all_seeds_lower_95:Q", title="CRPS minus the 10-seed average's (points)"),
        y2="minus_all_seeds_upper_95:Q",
    )
    line = base.mark_line(  # ty: ignore[missing-attribute]
        point=alt.OverlayMarkDef(color=ocf_theme.BRAND_ORANGE),
        color=ocf_theme.BRAND_ORANGE,
        aria=False,
    ).encode(x=x, y="minus_all_seeds:Q")
    zero = base.mark_rule(color="#666666", aria=False).encode(y=alt.datum(0))  # ty: ignore[missing-attribute]
    layered = alt.layer(band, line, zero, data=data).properties(width=PLOT_WIDTH, height=170)
    return (
        layered.facet(row=alt.Row("series:N", title=None, sort=list(SERIES_LABEL.values())))
        .resolve_scale(y="independent")
        .properties(  # ty: ignore[missing-union-attribute]
            title=alt.Title(
                "How much CRPS each seed count loses against 10 seeds",
                subtitle=[
                    "Line: mean over every combination of seeds. Grey rule: the 10-seed average.",
                    "Shade: 95% interval from resampling whole origin months.",
                    SCOPE_NOTE[scope],
                ],
            )
        )
    )


def per_seed(*, headline: dict[str, Any], scope: str) -> alt.TopLevelMixin:
    """Return the CRPS of each seed, the 2-seed average, and the 10-seed average, per series."""
    rows = []
    for row in headline["scope"][scope]["overall"]:
        model = row["model"]
        if model.startswith("seed_"):
            label, kind = f"Seed {model[5:]}", "Single seed"
            order = int(model[5:])
        elif model == "avg01":
            label, kind, order = "2-seed average", "2-seed average", 10
        elif model == "avg_all":
            label, kind, order = "10-seed average", "10-seed average", 11
        else:
            continue
        rows.append(
            {"series": SERIES_LABEL[row["time_series_id"]], "label": label, "kind": kind,
             "order": order, "crps": row["crps13"]}
        )  # fmt: skip
    data = pl.DataFrame(rows)
    kinds = ["Single seed", "2-seed average", "10-seed average"]
    chart = (
        alt.Chart(data)  # ty: ignore[missing-attribute]
        .mark_point(filled=True, size=70, aria=False)
        .encode(
            x=alt.X(
                "crps:Q",
                title="CRPS (points of capacity; lower is better)",
                scale=alt.Scale(zero=False),
                axis=alt.Axis(tickCount=6),
            ),
            y=alt.Y("label:N", sort=alt.EncodingSortField("order"), title=None),
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(
                    domain=kinds, range=[GREY, ocf_theme.DATA_BLUE, ocf_theme.BRAND_ORANGE]
                ),
                title=None,
                legend=alt.Legend(orient="top"),
            ),
        )
        .properties(width=PLOT_WIDTH, height=230)
    )
    return (
        chart.facet(row=alt.Row("series:N", title=None, sort=list(SERIES_LABEL.values())))
        .resolve_scale(x="independent")
        .properties(
            title=alt.Title(
                "CRPS of every seed and of the averages",
                subtitle=[
                    "Each dot is the CRPS over all scored rows of the scope. The 2-seed average is",
                    "seeds 0 and 1, which production serves.",
                    SCOPE_NOTE[scope],
                ],
            )
        )
    )


def loss_histories(*, fold: str) -> alt.TopLevelMixin:
    """Return the training and validation loss of every seed in one fold, fine-tune stage."""
    folder = score.root() / "arm_R" / "work" / "gsp" / "loss_history" / "finetune"
    rows, best = [], []
    for seed in mine.SEEDS:
        body = json.loads((folder / f"{fold}_s{seed}.json").read_text())
        for e in body["epochs"]:
            rows += [
                {"seed": seed, "epoch": e["epoch"], "loss": e["train"], "kind": "Training"},
                {"seed": seed, "epoch": e["epoch"], "loss": e["val"], "kind": "Validation"},
            ]
        stored = next(e for e in body["epochs"] if e["epoch"] == body["best_epoch"])
        best.append(
            {"seed": seed, "epoch": body["best_epoch"], "loss": stored["val"], "kind": "Validation"}
        )
    kinds = ["Training", "Validation"]
    colour = alt.Color(
        "kind:N",
        scale=alt.Scale(domain=kinds, range=[ocf_theme.DATA_BLUE, ocf_theme.BRAND_ORANGE]),
        title=None,
        legend=alt.Legend(orient="top"),
    )
    x = alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1, format="d"))
    lines = (
        alt.Chart(pl.DataFrame(rows))  # ty: ignore[missing-attribute]
        .mark_line(strokeWidth=1, opacity=0.7, aria=False)
        .encode(
            x=x,
            y=alt.Y("loss:Q", title="Negative log-likelihood", scale=alt.Scale(zero=False)),
            color=colour,
            detail="seed:N",
        )
    )
    stored = (
        alt.Chart(pl.DataFrame(best))  # ty: ignore[missing-attribute]
        .mark_point(filled=True, size=40, aria=False)
        .encode(x=x, y="loss:Q", color=colour)
    )
    return alt.layer(lines, stored).properties(
        width=PLOT_WIDTH,
        height=260,
        title=alt.Title(
            f"Fine-tuning loss of the {fold} fold, one line per seed (10 seeds)",
            subtitle=[
                "Training: the stored recency-weighted loss with dropout on, plus the model",
                "penalty and (in fine-tuning) the L2-SP anchor term, averaged over batches.",
                "Validation: the unweighted loss. Dots: the epoch of the stored weights.",
            ],
        ),
    )


def crps_by_lead(*, headline: dict[str, Any], scope: str) -> alt.TopLevelMixin:
    """Return the CRPS by lead band of four systems, per series."""
    rows = [
        {"series": SERIES_LABEL[r["time_series_id"]], "system": MODEL_LABEL[r["model"]],
         "lead_band": r["lead_band"], "crps": r["crps13"]}
        for r in headline["scope"][scope]["by_lead_band"]
        if r["model"] in MODEL_LABEL
    ]  # fmt: skip
    domain = list(SYSTEMS)
    base = alt.Chart(pl.DataFrame(rows)).encode(  # ty: ignore[missing-attribute]
        x=alt.X(
            "lead_band:N",
            sort=LEAD_ORDER,
            title="Lead from the 12:00 UTC origin",
            axis=alt.Axis(labelAngle=0),
        ),
        y=alt.Y("crps:Q", title="CRPS (points of capacity; lower is better)"),
        color=alt.Color(
            "system:N",
            scale=alt.Scale(domain=domain, range=[SYSTEMS[d] for d in domain]),
            title=None,
            legend=alt.Legend(orient="top", columns=2),
        ),
    )
    levels = (
        base.mark_line(point=True, aria=False)  # ty: ignore[missing-attribute]
        .properties(width=PLOT_WIDTH, height=190)
        .facet(spacing=25, row=alt.Row("series:N", title=None, sort=list(SERIES_LABEL.values())))
        .properties(
            title=alt.Title(
                "CRPS over NGED's 13 delivery levels by lead band",
                subtitle=[
                    "Climatology and the manual heuristic: experiment 740's stored forecasts.",
                    "The 2-seed average (seeds 0 and 1) lies under the 10-seed average here;",
                    "the second panel plots their difference. " + SCOPE_NOTE[scope],
                ],
            )
        )
    )
    wide = (
        pl.DataFrame(rows)
        .filter(pl.col("system").is_in([MODEL_LABEL["avg_all"], MODEL_LABEL["avg01"]]))
        .pivot(on="system", index=["series", "lead_band"], values="crps")
    )
    difference = wide.with_columns(
        difference=pl.col(MODEL_LABEL["avg_all"]) - pl.col(MODEL_LABEL["avg01"])
    )
    diff_chart = (
        alt.Chart(difference)  # ty: ignore[missing-attribute]
        .mark_line(point=True, aria=False, color=SYSTEMS[MODEL_LABEL["avg_all"]])
        .encode(
            x=alt.X(
                "lead_band:N",
                sort=LEAD_ORDER,
                title="Lead from the 12:00 UTC origin",
                axis=alt.Axis(labelAngle=0),
            ),
            y=alt.Y("difference:Q", title="10-seed minus 2-seed CRPS (points; below 0 is better)"),
        )
        .properties(width=PLOT_WIDTH, height=130)
        .facet(spacing=25, row=alt.Row("series:N", title=None, sort=list(SERIES_LABEL.values())))
        .properties(
            title=alt.Title(
                "CRPS of the 10-seed average minus the 2-seed average, by lead band",
                subtitle=SCOPE_NOTE[scope],
            )
        )
    )
    return alt.vconcat(levels, diff_chart, spacing=30)


def example_data(
    *, series: int, origin: datetime, truth: pl.DataFrame, capacity: float
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Return one origin's 10-seed quantile average, the seeds' medians, and the readings, in MW.

    Args:
        series: The series.
        origin: The 12:00 UTC origin.
        truth: The cleaned observed share of capacity.
        capacity: The series' capacity in MW.

    Returns:
        The averaged forecast (valid time and q05, q20, q50, q80, q95), the seeds' medians (valid
        time, seed, q50), and the readings (valid time and power).
    """
    month = origin.strftime("%Y-%m")
    keys = score.KEYS
    columns = ["q05", "q20", "q50", "q80", "q95"]
    frames = []
    for seed in mine.SEEDS:
        frame = score.read_window(path=score.seed_dir() / f"{month}_s{seed}.parquet").filter(
            pl.col("time_series_id") == series, pl.col("power_fcst_init_time") == origin
        )
        frames.append(frame.with_columns(seed=pl.lit(seed)))
    stacked = pl.concat(frames)
    mean = (
        stacked.group_by(keys[1:])
        .agg(pl.col(*columns).mean())
        .sort("valid_time")
        .with_columns(pl.col(*columns) * capacity)
    )
    medians = stacked.select("valid_time", "seed", q50=pl.col("q50") * capacity).sort(
        "seed", "valid_time"
    )
    start, end = mean["valid_time"].min(), mean["valid_time"].max()
    readings = truth.filter(
        pl.col("time_series_id") == series, pl.col("valid_time").is_between(start, end)
    ).select("valid_time", power=pl.col("observed") * capacity)
    return mean, medians, readings


def example_panel(
    *, data: tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame], days: int, title: str
) -> alt.LayerChart:
    """Return one panel of the first `days` days of a forecast against the readings."""
    mean, medians, readings = data
    end = mean["valid_time"].min() + timedelta(days=days)  # ty: ignore[unsupported-operator]
    mean = mean.filter(pl.col("valid_time") < end)
    readings = readings.filter(pl.col("valid_time") < end)
    medians = medians.filter(pl.col("valid_time") < end)
    if days > 2:
        medians = medians.filter(
            pl.col("valid_time").dt.minute() == 0
        )  # hourly keeps the file small
    axis = (
        alt.Axis(format="%a %d %b %H:%M", tickCount=5, labelAngle=0)
        if days <= 2
        else alt.Axis(format="%a %d %b", tickCount={"interval": "day", "step": 2}, labelAngle=0)
    )
    x = alt.X("valid_time:T", title=None, axis=axis)
    band90 = (
        alt.Chart(mean)  # ty: ignore[missing-attribute]
        .mark_area(color=ocf_theme.BRAND_ORANGE, opacity=0.2, aria=False)
        .encode(x=x, y=alt.Y("q05:Q", title="MW"), y2="q95:Q")
    )
    band60 = (
        alt.Chart(mean)  # ty: ignore[missing-attribute]
        .mark_area(color=ocf_theme.BRAND_ORANGE, opacity=0.35, aria=False)
        .encode(x=x, y="q20:Q", y2="q80:Q")
    )
    seeds = (
        alt.Chart(medians)  # ty: ignore[missing-attribute]
        .mark_line(color=GREY, strokeWidth=0.6, opacity=0.8, aria=False)
        .encode(x=x, y="q50:Q", detail="seed:N")
    )
    median = (
        alt.Chart(mean)  # ty: ignore[missing-attribute]
        .mark_line(color=ocf_theme.BRAND_ORANGE, strokeWidth=1.5, aria=False)
        .encode(x=x, y="q50:Q")
    )
    obs = (
        alt.Chart(readings)  # ty: ignore[missing-attribute]
        .mark_line(color="#222222", strokeWidth=1, aria=False)
        .encode(x=x, y="power:Q")
    )
    layered = alt.layer(band90, band60, seeds, median, obs).properties(
        width=PLOT_WIDTH, height=130, title=title
    )
    return cast("alt.LayerChart", layered)  # `properties` is typed as returning a union


def forecast_examples(
    *, series: int, origins: dict[str, datetime], truth: pl.DataFrame, capacity: float
) -> alt.TopLevelMixin:
    """Return a day-ahead and a 14-day panel from each origin, for one series."""
    panels = []
    for season, origin in origins.items():
        data = example_data(series=series, origin=origin, truth=truth, capacity=capacity)
        stamp = origin.strftime("%d %B %Y")
        panels.append(
            example_panel(data=data, days=1, title=f"{season}: first day from 12:00 UTC on {stamp}")
        )
        panels.append(
            example_panel(
                data=data, days=14, title=f"{season}: all 14 days from 12:00 UTC on {stamp}"
            )
        )
    return alt.vconcat(*panels, spacing=18).properties(
        title=alt.Title(
            f"{SERIES_LABEL[series]}: 10-seed forecasts against the cleaned readings",
            subtitle=[
                "Black: cleaned readings. Orange line: median of the 10-seed quantile average;",
                "dark shade: its 20% to 80% quantiles; light shade: its 5% to 95% quantiles.",
                "Thin grey lines: the medians of the 10 single seeds.",
            ],
        )
    )


def run(*, args: argparse.Namespace) -> None:
    """Draw and save every figure."""
    headline = json.loads((score.root() / "scores" / "headline.json").read_text())
    out: Path = args.out
    scope: str = args.scope
    save(chart=seed_count_curve(headline=headline, scope=scope), out=out, name="seed_count_curve")
    save(chart=seed_count_gain(headline=headline, scope=scope), out=out, name="seed_count_gain")
    save(chart=per_seed(headline=headline, scope=scope), out=out, name="crps_per_seed")
    save(chart=loss_histories(fold=args.loss_fold), out=out, name="loss_histories")
    save(chart=crps_by_lead(headline=headline, scope=scope), out=out, name="crps_by_lead")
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


def main() -> None:
    """Parse the arguments and draw the figures."""
    run(args=parse_args())


if __name__ == "__main__":
    main()
