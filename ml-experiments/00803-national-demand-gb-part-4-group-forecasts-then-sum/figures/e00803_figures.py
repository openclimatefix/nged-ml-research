r"""Experiment 803: the page's four figures and the numbers they print.

Reads the full run's stored pairs under `DATA_PATH_INTERNAL` and writes four SVG files beside
`result.md`. This file lives in a subfolder so that it is not one of the hashed top-level scripts.

```bash
PYTHONPATH=$(python ml-experiments/00803-*/e00803_paths.py) .venv/bin/python \\
    ml-experiments/00803-*/figures/e00803_figures.py
```
"""

import json
from pathlib import Path
from typing import Final

import altair as alt
import polars as pl
import torch
from e00799_world import source_dir
from e00803_gate import experiment_dir, pair_dir
from e00803_score import gather
from e00803_settings import GROUP_IDS, RUN
from plotting import ocf_theme as theme

DOCS_DIR: Final[Path] = Path(__file__).resolve().parents[3] / (
    "docs/ml-experiments/00803-national-demand-gb-part-4-group-forecasts-then-sum"
)
WIDTH: Final[int] = 680
H1_COLOUR: Final[str] = theme.DATA_BLUE
ALL15_COLOUR: Final[str] = theme.BRAND_ORANGE
H2_COLOUR: Final[str] = theme.DATA_PURPLE
INDO_COLOUR: Final[str] = "#222222"
HOUR_TICKS: Final[list[int]] = [0, 24, 48, 72, 96]
WINTER_FIRST_DAY: Final[str] = "2026-01-12"
SUMMER_FIRST_DAY: Final[str] = "2025-07-14"
SEEDS: Final[tuple[int, ...]] = (0, 1, 2)


def monthly_differences(*, root: Path) -> pl.DataFrame:
    """Return each month's MAE difference from `K1-Ns`, in MW, averaged over the 3 seeds."""
    months = list(RUN.country.dev_months)
    losses, _ = gather(
        root=root,
        months=months,
        seeds=SEEDS,
        arms=["h1", "h1-all15"],
        source=source_dir(settings=RUN),
    )
    mae = (
        losses.group_by("system", "month", "seed")
        .agg(mae=pl.col("ae").mean())
        .group_by("system", "month")
        .agg(mae=pl.col("mae").mean())
    )
    base = mae.filter(pl.col("system") == "k1-ns").select("month", base=pl.col("mae"))
    return (
        mae.filter(pl.col("system").is_in(["h1", "h1-all15"]))
        .join(base, on="month")
        .with_columns(diff=pl.col("mae") - pl.col("base"))
        .sort("month")
    )


def figure_monthly(*, diffs: pl.DataFrame) -> alt.Chart:
    """Draw the monthly differences of `H1` and `H1-all15` from `K1-Ns`."""
    frame = diffs.with_columns(
        arm=pl.when(pl.col("system") == "h1").then(pl.lit("H1")).otherwise(pl.lit("H1-all15")),
        month_start=pl.col("month").str.to_date("%Y-%m"),
    )
    colours = alt.Scale(domain=["H1", "H1-all15"], range=[H1_COLOUR, ALL15_COLOUR])
    x = alt.X("month_start:T", title="Test month", axis=alt.Axis(format="%Y-%m", tickCount=7))
    y = alt.Y("diff:Q", title="MAE minus K1-Ns's (MW; below 0 is better)")
    lines = (
        alt.Chart(frame)  # ty: ignore[missing-attribute]
        .mark_line(strokeWidth=1.6, point=alt.OverlayMarkDef(size=36))
        .encode(
            x=x,
            y=y,
            color=alt.Color("arm:N", scale=colours, legend=alt.Legend(title="Arm", orient="top")),
        )
    )
    zero = pl.DataFrame({"y": [0.0], "label": ["Same MAE as K1-Ns"]})
    rule = (
        alt.Chart(zero)  # ty: ignore[missing-attribute]
        .mark_rule(strokeDash=[5, 4], color="#555555")
        .encode(
            y="y:Q",
            strokeDash=alt.StrokeDash(
                "label:N",
                scale=alt.Scale(domain=["Same MAE as K1-Ns"], range=[[5, 4]]),
                legend=alt.Legend(title="Reference", orient="top", symbolStrokeColor="#555555"),
            ),
        )
    )
    return (
        alt.layer(rule, lines)  # ty: ignore[invalid-explicit-return]
        .properties(
            width=WIDTH - 90,
            height=240,
            title=alt.TitleParams(
                "Each test month's MAE of the median forecast minus K1-Ns's, mean of 3 seeds",
                subtitle=["41 development months, January 2023 to May 2026. Smaller is better."],
                anchor="start",
                fontSize=13,
                subtitleFontSize=11,
            ),
        )
        .configure_view(stroke=None)
    )


def forecast_frame(*, root: Path, first_day: str, month: str) -> pl.DataFrame:
    """Return 4 consecutive days of `H1` seed 0's national forecast and INDO, by hour."""
    path = pair_dir(root=root, month=month, seed=0) / "h1" / "predictions.parquet"
    frame = (
        pl.read_parquet(path)
        .filter((pl.col("row_kind") == "test") & (pl.col("series_id") == "GB"))
        .sort("time")
    )
    start = pl.lit(first_day).str.to_date()
    window = frame.filter(
        (pl.col("local_date") >= start) & (pl.col("local_date") < start + pl.duration(days=4))
    )
    return window.with_columns(hour=pl.int_range(pl.len())).select(
        "hour",
        indo=pl.col("target_mw") / 1000,
        median=pl.col("q50") / 1000,
        low=pl.col("q05") / 1000,
        high=pl.col("q95") / 1000,
    )


def forecast_panel(*, frame: pl.DataFrame, title: str, show_legend: bool) -> alt.Chart:
    """Draw one 4-day panel: the 5% to 95% band, the median, and INDO."""
    kinds = ["INDO (what happened)", "H1 median forecast", "H1 5% to 95% band"]
    band_kind = kinds[2]
    x = alt.X(
        "hour:Q",
        title="Hours since 00:00 of the first day",
        axis=alt.Axis(values=HOUR_TICKS),
        scale=alt.Scale(domain=[0, 96]),
    )
    scale = alt.Scale(domain=kinds[:2], range=[INDO_COLOUR, H1_COLOUR])
    band_scale = alt.Scale(domain=[band_kind], range=[H1_COLOUR])
    legend = alt.Legend(title=None, orient="top", symbolType="stroke") if show_legend else None
    band_legend = (
        alt.Legend(title=None, orient="top", symbolType="square", symbolOpacity=0.25)
        if show_legend
        else None
    )
    band = (
        alt.Chart(frame.with_columns(kind=pl.lit(kinds[2])))  # ty: ignore[missing-attribute]
        .mark_area(opacity=0.25)
        .encode(
            x=x,
            y=alt.Y("low:Q", title="National demand (GW)", scale=alt.Scale(zero=False)),
            y2="high:Q",
            fill=alt.Fill("kind:N", scale=band_scale, legend=band_legend),
        )
    )
    median = (
        alt.Chart(frame.with_columns(kind=pl.lit(kinds[1])))  # ty: ignore[missing-attribute]
        .mark_line(strokeWidth=1.6)
        .encode(x=x, y="median:Q", color=alt.Color("kind:N", scale=scale, legend=legend))
    )
    indo = (
        alt.Chart(frame.with_columns(kind=pl.lit(kinds[0])))  # ty: ignore[missing-attribute]
        .mark_line(strokeWidth=1.6)
        .encode(x=x, y="indo:Q", color=alt.Color("kind:N", scale=scale, legend=legend))
    )
    return alt.layer(band, median, indo).properties(  # ty: ignore[invalid-explicit-return]
        width=WIDTH - 90, height=150, title=alt.TitleParams(title, anchor="start", fontSize=12)
    )


def figure_forecasts(*, root: Path) -> alt.Chart:
    """Draw a winter and a summer 4-day window."""
    winter = forecast_frame(root=root, first_day=WINTER_FIRST_DAY, month="2026-01")
    summer = forecast_frame(root=root, first_day=SUMMER_FIRST_DAY, month="2025-07")
    return alt.vconcat(  # ty: ignore[invalid-explicit-return]
        forecast_panel(
            frame=winter, title="Four winter days, 12 to 15 January 2026", show_legend=True
        ),
        forecast_panel(
            frame=summer, title="Four summer days, 14 to 17 July 2025", show_legend=False
        ),
    ).configure_view(stroke=None)


def figure_losses(*, root: Path) -> alt.Chart:
    """Draw stage 2's training and held-week loss against the epoch, for fold 2025-01 seed 0."""
    losses = json.loads((pair_dir(root=root, month="2025-01", seed=0) / "losses.json").read_text())
    rows = []
    for arm in ("h1", "h2", "h1-all15"):
        for record in losses[arm]:
            rows.append(
                {
                    "arm": arm.upper(),
                    "epoch": record["epoch"],
                    "loss": record["train_loss"],
                    "split": "Training rows",
                }
            )
            rows.append(
                {
                    "arm": arm.upper(),
                    "epoch": record["epoch"],
                    "loss": record["val_nll"],
                    "split": "Held-out weeks",
                }
            )
    frame = pl.DataFrame(rows)
    kept = []
    for arm in ("h1", "h2", "h1-all15"):
        summary = json.loads(
            (pair_dir(root=root, month="2025-01", seed=0) / arm / "summary.json").read_text()
        )
        epoch = summary["best_epoch"]
        value = next(r["val_nll"] for r in losses[arm] if r["epoch"] == epoch)
        kept.append(
            {"arm": arm.upper(), "epoch": epoch, "loss": value, "mark": "Kept epoch (stored model)"}
        )
    arms = alt.Scale(domain=["H1", "H2", "H1-ALL15"], range=[H1_COLOUR, H2_COLOUR, ALL15_COLOUR])
    marks = (
        alt.Chart(pl.DataFrame(kept))  # ty: ignore[missing-attribute]
        .mark_point(filled=True, size=90, shape="diamond", stroke="#222222", strokeWidth=1)
        .encode(
            x="epoch:Q",
            y="loss:Q",
            color=alt.Color("arm:N", scale=arms, legend=None),
            shape=alt.Shape(
                "mark:N",
                scale=alt.Scale(domain=["Kept epoch (stored model)"], range=["diamond"]),
                legend=alt.Legend(title="Mark", orient="top"),
            ),
        )
    )
    dashes = alt.Scale(domain=["Training rows", "Held-out weeks"], range=[[1, 0], [5, 3]])
    lines = (
        alt.Chart(frame)  # ty: ignore[missing-attribute]
        .mark_line(strokeWidth=1.6)
        .encode(
            x=alt.X("epoch:Q", title="Stage 2 epoch"),
            y=alt.Y(
                "loss:Q",
                title="Negative log-likelihood (lower is better)",
                scale=alt.Scale(zero=False),
            ),
            color=alt.Color("arm:N", scale=arms, legend=alt.Legend(title="Arm", orient="top")),
            strokeDash=alt.StrokeDash(
                "split:N",
                scale=dashes,
                legend=alt.Legend(title="Rows", orient="top", symbolStrokeColor="#555555"),
            ),
        )
    )
    return (
        alt.layer(lines, marks)  # ty: ignore[invalid-explicit-return]
        .properties(
            width=WIDTH - 90,
            height=220,
            title=alt.TitleParams(
                "Stage 2 loss by epoch, fold of January 2025, seed 0",
                subtitle=["The kept epoch is the one with the lowest held-out loss."],
                anchor="start",
                fontSize=13,
                subtitleFontSize=11,
            ),
        )
        .configure_view(stroke=None)
    )


def ridge_coefficients(*, root: Path) -> pl.DataFrame:
    """Return `H1`'s ridge-offset coefficient on each group's mixture mean, by fold and seed."""
    rows = []
    for month in RUN.country.dev_months:
        for seed in SEEDS:
            path = pair_dir(root=root, month=month, seed=seed) / "h1" / "stage2.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            for group, value in zip(GROUP_IDS, state["ridge_coef"].numpy(), strict=True):
                rows.append({"group": group, "month": month, "seed": seed, "coef": float(value)})
    return pl.DataFrame(rows)


def figure_ridge(*, coefs: pl.DataFrame) -> alt.Chart:
    """Draw the mean and the spread over folds of each group's ridge coefficient."""
    summary = coefs.group_by("group").agg(
        mean=pl.col("coef").mean(),
        low=pl.col("coef").quantile(0.1),
        high=pl.col("coef").quantile(0.9),
    )
    base = alt.Chart(summary.with_columns(kind=pl.lit("10% to 90% of the 123 fits"))).encode(
        y=alt.Y("group:N", sort=list(GROUP_IDS), title="GSP group (Elexon group ID)")
    )
    bars = base.mark_rule(strokeWidth=2).encode(  # ty: ignore[missing-attribute]
        x=alt.X("low:Q", title="Standardised national demand per standardised group forecast mean"),
        x2="high:Q",
        color=alt.Color(
            "kind:N",
            scale=alt.Scale(domain=["10% to 90% of the 123 fits"], range=[H1_COLOUR]),
            legend=alt.Legend(title="Range", orient="top"),
        ),
    )
    dots = (
        alt.Chart(summary.with_columns(kind=pl.lit("Mean over folds and seeds")))  # ty: ignore[missing-attribute]
        .mark_point(filled=True, size=50, color=INDO_COLOUR)
        .encode(
            y=alt.Y("group:N", sort=list(GROUP_IDS)),
            x="mean:Q",
            shape=alt.Shape(
                "kind:N",
                scale=alt.Scale(domain=["Mean over folds and seeds"], range=["circle"]),
                legend=alt.Legend(title="Dot", orient="top"),
            ),
        )
    )
    return (
        alt.layer(bars, dots)  # ty: ignore[invalid-explicit-return]
        .properties(
            width=WIDTH - 140,
            height=300,
            title=alt.TitleParams(
                "H1's ridge offset: how much each group's forecast moves the national forecast",
                anchor="start",
                fontSize=13,
            ),
        )
        .configure_view(stroke=None)
    )


def main() -> None:
    """Write the four figures and print the numbers behind them."""
    root = experiment_dir()
    diffs = monthly_differences(root=root)
    for arm in ("h1", "h1-all15"):
        one = diffs.filter(pl.col("system") == arm)["diff"]
        print(
            f"{arm}: {int((one < 0).sum())} of {one.len()} months below K1-Ns; "
            f"mean difference {one.mean():.1f} MW; best {one.min():.1f}, worst {one.max():.1f} MW"
        )
    coefs = ridge_coefficients(root=root)
    summary = coefs.group_by("group").agg(mean=pl.col("coef").mean(), sd=pl.col("coef").std())
    print(summary.sort("group"))
    fit_sums = coefs.group_by(["month", "seed"]).agg(total=pl.col("coef").sum())
    print(f"ridge coefficient sum, mean over fits: {fit_sums['total'].mean():.3f}")
    charts = {
        "fig_monthly_differences": figure_monthly(diffs=diffs),
        "fig_forecast_examples": figure_forecasts(root=root),
        "fig_stage2_losses": figure_losses(root=root),
        "fig_ridge_coefficients": figure_ridge(coefs=coefs),
    }
    for name, chart in charts.items():
        chart.save(str(DOCS_DIR / f"{name}.svg"))
        print("wrote", name)


if __name__ == "__main__":
    main()
