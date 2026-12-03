"""Experiment 740: the write-up's figures, as optimised SVG files (CPU, read only).

Reads the experiment root (`E00740_ROOT`, or the data folder): `scores/{rows}/contrasts.json`, each
arm's stored 13-level forecasts and observed power, and the saved loss histories. Writes four
charts into `docs/ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/` (or `--out`), each
run through `npx svgo@4 --multipass --precision=1 --final-newline`:

- `crps_by_lead.svg`: CRPS over the 13 delivery levels by lead band, per series, for arms R and W,
  the climatology, and the manual heuristic (two-seed average);
- `monthly_r_minus_w.svg`: R minus W CRPS per fold and series, with the band of arm R's own seed-0
  against seed-1 gap;
- `forecast_examples.svg`: per series and arm, the first week of a forecast from a winter fold
  (`--month`) beside the first week of a forecast from a summer fold (`--summer-month`), and the
  winter forecast's full 14 days, against the observed power (arm W's series 28 in its own, wrong
  sign);
- `loss_histories.svg`: training and validation loss against epoch for one fold and seed per arm,
  with the epoch of the stored weights marked.

Series 27 and 28 are grid supply points (substations), not generators, so the charts name them and
put calendar dates on the axes.

Usage: python e00740_figures.py [--rows {test|validation}] [--month 2026-01]
    [--summer-month 2026-07] [--seed 0] [--out DIR]
"""

import argparse
import json
import subprocess
from datetime import timedelta
from pathlib import Path
from typing import Any, Final, cast

import altair as alt
import e00740_common as mine
import polars as pl
from plotting import ocf_theme  # registers and enables the OCF theme

WIDTH: Final[int] = 680
"""`studies.charts.CONTENT_WIDTH_PX`, the width of the docs text column."""
DOCS: Final[Path] = mine.CODE_DIR.parents[1] / "docs" / "ml-experiments" / mine.NAME
SERIES_LABEL: Final[dict[int, str]] = {
    mine.SERIES_28: "Series 28 (D1)",
    mine.SERIES_27: "Series 27 (D6)",
}
SYSTEMS: Final[dict[str, str]] = {
    "Arm R (sign repaired)": ocf_theme.BRAND_ORANGE,
    "Arm W (wrong sign)": ocf_theme.DATA_BLUE,
    "Climatology": ocf_theme.DATA_GREEN,
    "Manual heuristic": ocf_theme.DATA_PURPLE,
}
LEAD_ORDER: Final[list[str]] = [
    f"days {a} to {b}" for a, b in ((0, 1), (1, 3), (3, 7), (7, 10), (10, 14))
]
KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--month", default="2026-01", help="winter fold of the examples")
    parser.add_argument("--summer-month", default="2026-07", help="summer fold of the examples")
    parser.add_argument("--seed", type=int, default=0, help="seed of the loss-history example")
    parser.add_argument("--out", type=Path, default=DOCS)
    return parser.parse_args()


def save(*, chart: alt.TopLevelMixin, out: Path, name: str) -> None:
    """Write the chart as SVG, optimise it with svgo, and check its size."""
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


def colour(*, domain: list[str]) -> alt.Scale:
    """Return the colour scale of the systems in `domain`."""
    return alt.Scale(domain=domain, range=[SYSTEMS[d] for d in domain])


def summary_frame(*, contrasts: dict[str, Any]) -> pl.DataFrame:
    """Return the contrasts' summary rows with a system label."""
    frame = pl.DataFrame(contrasts["summary"], infer_schema_length=None)
    system = (
        pl.when(pl.col("model") == "network")
        .then(
            pl.when(pl.col("arm") == "R")
            .then(pl.lit("Arm R (sign repaired)"))
            .otherwise(pl.lit("Arm W (wrong sign)"))
        )
        .when((pl.col("model") == "climatology") & (pl.col("arm") == "R"))
        .then(pl.lit("Climatology"))
        .when((pl.col("model") == "manual_heuristic") & (pl.col("arm") == "R"))
        .then(pl.lit("Manual heuristic"))
        .otherwise(None)
    )
    return frame.with_columns(
        system=system, series=pl.col("time_series_id").replace_strict(SERIES_LABEL)
    )


def crps_by_lead(*, summary: pl.DataFrame, rows: str) -> alt.TopLevelMixin:
    """Return figure (a): CRPS by lead band, per series and system."""
    data = summary.filter(
        pl.col("slice") == "lead_band", pl.col("seed") == -1, pl.col("system").is_not_null()
    ).select("series", "system", "lead_band", crps=pl.col("crps13") * 100)
    domain = list(SYSTEMS)
    base = alt.Chart(data).encode(
        x=alt.X("lead_band:N", sort=LEAD_ORDER, title="Lead from the 12:00 UTC origin"),
        y=alt.Y("crps:Q", title="CRPS (pts; smaller is better)"),
        color=alt.Color(
            "system:N", scale=colour(domain=domain), title=None, legend=alt.Legend(orient="top")
        ),
    )
    lines = base.mark_line(point=True, aria=False)
    return (
        lines.properties(width=WIDTH - 80, height=180)  # ty: ignore[unresolved-attribute]
        .facet(row=alt.Row("series:N", title=None))
        .properties(
            title=alt.Title(
                "CRPS over NGED's 13 delivery levels by lead band",
                subtitle=[
                    f"Two-seed average; {rows} rows of the 12 monthly folds. Climatology and the",
                    "manual heuristic are trained on each fold's own window.",
                ],
            )
        )
    )


def monthly_gap(*, summary: pl.DataFrame) -> alt.TopLevelMixin:
    """Return figure (b): R minus W CRPS per fold and series, with arm R's seed gap as a band."""
    nets = summary.filter(pl.col("slice") == "month", pl.col("model") == "network")
    wide = nets.pivot(on=["arm", "seed"], index=["series", "month"], values="crps13")
    data = wide.select(
        "series",
        "month",
        gap=(pl.col('{"R",-1}') - pl.col('{"W",-1}')) * 100,
        seed0=(pl.col('{"R",0}') - pl.col('{"W",0}')) * 100,
        seed1=(pl.col('{"R",1}') - pl.col('{"W",1}')) * 100,
        noise=(pl.col('{"R",0}') - pl.col('{"R",1}')).abs() * 100,
    ).with_columns(lo=-pl.col("noise"), hi=pl.col("noise"))
    panels = []
    for series in SERIES_LABEL.values():
        mine_rows = data.filter(pl.col("series") == series).sort("month")
        seeds = mine_rows.unpivot(
            on=["seed0", "seed1"], index="month", variable_name="seed", value_name="value"
        )
        x = alt.X("month:O", title="Fold (test month)")
        band = (
            alt.Chart(mine_rows)  # ty: ignore[unresolved-attribute]
            .mark_bar(color=ocf_theme.DATA_SKY_LIGHT, opacity=0.8, width=24, aria=False)
            .encode(x=x, y=alt.Y("lo:Q", title="R − W (pts)"), y2="hi:Q")
        )
        zero = (
            alt.Chart(pl.DataFrame({"y": [0.0]}))  # ty: ignore[unresolved-attribute]
            .mark_rule(color="#666666")
            .encode(y="y:Q")
        )
        line = (
            alt.Chart(mine_rows)  # ty: ignore[unresolved-attribute]
            .mark_line(
                point=alt.OverlayMarkDef(color=ocf_theme.BRAND_ORANGE, size=50),
                color=ocf_theme.BRAND_ORANGE,
                aria=False,
            )
            .encode(x=x, y="gap:Q")
        )
        dots = (
            alt.Chart(seeds)  # ty: ignore[unresolved-attribute]
            .mark_point(color=ocf_theme.BRAND_ORANGE, shape="cross", size=40, aria=False)
            .encode(x=x, y="value:Q")
        )
        panels.append(
            alt.layer(band, zero, line, dots).properties(width=WIDTH - 80, height=170, title=series)
        )
    return alt.vconcat(*panels).properties(
        title=alt.Title(
            "Arm R minus arm W, CRPS over 13 levels, per fold (negative favours R)",
            subtitle=[
                "Line: two-seed average difference. Crosses: each seed's difference. Shaded",
                "bar: plus or minus arm R's own seed 0 against seed 1 gap in the same fold.",
                "Grey rule: no difference.",
            ],
        )
    )


def forecasts(*, arm: mine.ArmType, month: str) -> pl.DataFrame:
    """Return the arm's seed-average 13-level forecast of the fold (whatever seeds are stored)."""
    folder = mine.arm_root(arm=arm) / "work" / mine.GROUP / "seed_preds13" / mine.TAG
    frames = [pl.read_parquet(p) for p in sorted(folder.glob(f"{month}_s*.parquet"))]
    if not frames:
        msg = f"no 13-level forecasts of {month} under {folder}"
        raise FileNotFoundError(msg)
    stacked = pl.concat(frames).with_columns(pl.col("time_series_id").cast(pl.Int32))
    return stacked.group_by(KEYS).agg(pl.col("q05", "q50", "q95").mean()).sort(KEYS)


def forecast_panel(
    *,
    table: pl.DataFrame,
    truth: pl.DataFrame,
    arm: mine.ArmType,
    days: int,
    width: int,
    title: str,
) -> alt.LayerChart:
    """Return one panel: the first `days` days of the forecast from the fold's first origin."""
    origin = table["power_fcst_init_time"].min()
    start = origin + timedelta(hours=3)  # ty: ignore[unsupported-operator]
    end = start + timedelta(days=days)
    f = table.filter(
        pl.col("power_fcst_init_time") == origin,
        pl.col("valid_time") >= start,
        pl.col("valid_time") < end,
    )
    t = truth.filter(pl.col("valid_time") >= start, pl.col("valid_time") < end)
    step = 2 if days <= 7 else 1  # a one-week panel is half width, so label every other day
    axis = alt.Axis(format="%a %d %b", tickCount={"interval": "day", "step": step}, labelAngle=0)
    hue = SYSTEMS[next(s for s in SYSTEMS if f"Arm {arm}" in s)]
    band = (
        alt.Chart(f)  # ty: ignore[unresolved-attribute]
        .mark_area(color=hue, opacity=0.25, aria=False)
        .encode(
            x=alt.X("valid_time:T", title=None, axis=axis), y=alt.Y("q05:Q", title="MW"), y2="q95:Q"
        )
    )
    median = alt.Chart(f).mark_line(color=hue, aria=False).encode(x="valid_time:T", y="q50:Q")  # ty: ignore[unresolved-attribute]
    obs = (
        alt.Chart(t)  # ty: ignore[unresolved-attribute]
        .mark_line(color="#222222", strokeWidth=1, aria=False)
        .encode(x="valid_time:T", y="power:Q")
    )
    layered = alt.layer(band, median, obs).properties(width=width, height=110, title=title)
    return cast("alt.LayerChart", layered)  # `properties` is typed as returning a union


def forecast_examples(
    *, month: str, summer_month: str, capacity: dict[int, float]
) -> alt.TopLevelMixin:
    """Return figure (c): a winter and a summer week and a winter 14 days, per series and arm."""
    observed = pl.read_parquet(
        mine.observed_path(arm="R"), columns=["time_series_id", "valid_time", "power"]
    )
    observed = observed.with_columns(pl.col("time_series_id").cast(pl.Int32))
    tables = {
        (arm, m): forecasts(arm=arm, month=m) for arm in mine.ARMS for m in (month, summer_month)
    }
    half = (WIDTH - 80 - 20 - 60) // 2  # leaves room for the second panel's y axis
    groups: list[alt.VConcatChart] = []
    for series in (mine.SERIES_28, mine.SERIES_27):
        for arm in mine.ARMS:
            sign = -1.0 if arm == "W" and series == mine.SERIES_28 else 1.0
            truth = observed.filter(pl.col("time_series_id") == series).with_columns(
                power=pl.col("power") * sign
            )
            label = f"{SERIES_LABEL[series]}, arm {arm}" + (
                " (wrong sign, as arm W sees it)" if sign < 0 else ""
            )

            def table(*, m: str, arm: mine.ArmType = arm, series: int = series) -> pl.DataFrame:
                """Return the arm's forecast of fold `m` for the series, in MW."""
                return (
                    tables[(arm, m)]
                    .filter(pl.col("time_series_id") == series)
                    .with_columns(pl.col("q05", "q50", "q95") * capacity[series])
                )

            weeks = [
                forecast_panel(
                    table=table(m=m),
                    truth=truth,
                    arm=arm,
                    days=7,
                    width=half,
                    title=f"First week, {m} fold",
                )
                for m in (month, summer_month)
            ]
            fortnight = forecast_panel(
                table=table(m=month),
                truth=truth,
                arm=arm,
                days=14,
                width=WIDTH - 80,
                title=f"14 days, {month} fold",
            )
            groups.append(
                alt.vconcat(
                    alt.hconcat(*weeks, spacing=20),
                    fortnight,
                    title=alt.Title(label, fontSize=14, anchor="start"),
                )
            )
    return alt.vconcat(*groups, spacing=30).properties(
        title=alt.Title(
            f"Forecasts from the first origin of a winter ({month}) and a summer ({summer_month}) "
            "fold",
            subtitle=[
                "Shaded: 5% to 95% quantiles. Coloured line: median. Black line: observed",
                "power (uncleaned). Two-seed average where both seeds are stored.",
            ],
        )
    )


def loss_histories(*, month: str, seed: int) -> alt.TopLevelMixin:
    """Return figure (d): training and validation loss by epoch per arm, stored epoch marked."""
    panels = []
    for arm in mine.ARMS:
        path = (
            mine.arm_root(arm=arm)
            / "work"
            / mine.GROUP
            / "loss_history"
            / "finetune"
            / f"{month}_s{seed}.json"
        )
        body = json.loads(path.read_text())
        rows = []
        for e in body["epochs"]:
            rows += [
                {"epoch": e["epoch"], "loss": e["train"], "kind": "Training"},
                {"epoch": e["epoch"], "loss": e["val"], "kind": "Validation"},
            ]
        data = pl.DataFrame(rows)
        line = (
            alt.Chart(data)  # ty: ignore[unresolved-attribute]
            .mark_line(point=True, aria=False)
            .encode(
                x=alt.X(
                    "epoch:Q",
                    title="Epoch",
                    axis=alt.Axis(tickMinStep=1, format="d"),
                    # start at 0 so a stored epoch of 1 sits clear of the axis
                    scale=alt.Scale(domain=[0, int(data["epoch"].max())]),  # ty: ignore[invalid-argument-type]
                ),
                y=alt.Y("loss:Q", title="NLL", scale=alt.Scale(zero=False)),
                color=alt.Color(
                    "kind:N",
                    scale=alt.Scale(
                        domain=["Training", "Validation"],
                        range=[ocf_theme.DATA_BLUE, ocf_theme.BRAND_ORANGE],
                    ),
                    title=None,
                    legend=alt.Legend(orient="top"),
                ),
                detail="kind:N",
            )
        )
        best = pl.DataFrame({"epoch": [body["best_epoch"]], "label": ["stored"]})
        rule = (
            alt.Chart(best)  # ty: ignore[unresolved-attribute]
            .mark_rule(color="#333333", strokeDash=[5, 3], strokeWidth=2)
            .encode(x="epoch:Q")
        )
        text = (
            alt.Chart(best)  # ty: ignore[unresolved-attribute]
            .mark_text(align="left", dx=4, dy=-60, color="#333333")
            .encode(x="epoch:Q", text="label:N")
        )
        panels.append(
            alt.layer(line, rule, text).properties(width=WIDTH - 80, height=150, title=f"Arm {arm}")
        )
    return alt.vconcat(*panels).properties(
        title=alt.Title(
            f"Fine-tuning loss of the {month} fold, seed {seed}",
            subtitle=[
                "Training: the recency-weighted negative log-likelihood (NLL) with dropout on,",
                "averaged over the batches during each epoch. Validation: the unweighted NLL.",
                "Dashed rule: the epoch of the stored weights (lowest validation loss).",
            ],
        )
    )


def run(*, args: argparse.Namespace) -> None:
    """Draw and save every figure."""
    root = mine.experiment_root()
    contrasts = json.loads((root / "scores" / args.rows / "contrasts.json").read_text())
    summary = summary_frame(contrasts=contrasts)
    totals = summary.filter(
        pl.col("slice") == "all", pl.col("model") == "network", pl.col("arm") == "R"
    )
    capacity = {
        int(r["time_series_id"]): r["abs_err_mw"] / r["abs_err"]
        for r in totals.iter_rows(named=True)
    }
    save(chart=crps_by_lead(summary=summary, rows=args.rows), out=args.out, name="crps_by_lead")
    save(chart=monthly_gap(summary=summary), out=args.out, name="monthly_r_minus_w")
    save(
        chart=forecast_examples(
            month=args.month, summer_month=args.summer_month, capacity=capacity
        ),
        out=args.out,
        name="forecast_examples",
    )
    save(
        chart=loss_histories(month=args.month, seed=args.seed), out=args.out, name="loss_histories"
    )


def main() -> None:
    """Parse the arguments and draw the figures."""
    run(args=parse_args())


if __name__ == "__main__":
    main()
