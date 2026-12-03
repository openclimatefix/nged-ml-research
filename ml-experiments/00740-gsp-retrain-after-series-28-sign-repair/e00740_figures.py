"""Experiment 740: the write-up's figures, as optimised SVG files (CPU, read only).

Reads the experiment root (`E00740_ROOT`, or the data folder): `scores/{rows}/contrasts.json`, each
arm's stored 13-level forecasts and observed power, and the saved loss histories. Writes four
charts into `docs/ml-experiments/00740-gsp-retrain-after-series-28-sign-repair/` (or `--out`), each
run through `npx svgo@4 --multipass --precision=1 --final-newline`:

- `crps_by_lead.svg`: CRPS over the 13 delivery levels by lead band, per series, for arms R and W,
  the climatology, and the manual heuristic (two-seed average);
- `monthly_r_minus_w.svg`: R minus W CRPS per fold and series, with the band of arm R's own seed-0
  against seed-1 gap;
- `forecast_examples.svg`: one day-ahead window and one full 14-day forecast per series, arms R and
  W, against the observed power (arm W's series 28 in its own, wrong sign);
- `loss_histories.svg`: training and validation loss against epoch for one fold and seed per arm,
  with the epoch of the stored weights marked.

Series 27 and 28 are grid supply points (substations), not generators, so the charts name them and
put calendar dates on the axes.

Usage: python e00740_figures.py [--rows {test|validation}] [--month 2026-01] [--seed 0] [--out DIR]
"""

import argparse
import json
import subprocess
from datetime import timedelta
from pathlib import Path
from typing import Any, Final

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
    parser.add_argument("--month", default="2026-01", help="fold of the forecast and loss examples")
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
    """Return figure (b): R minus W CRPS per fold, with arm R's seed gap as a band."""
    nets = summary.filter(pl.col("slice") == "month", pl.col("model") == "network")
    wide = nets.pivot(on=["arm", "seed"], index=["series", "month"], values="crps13")
    data = wide.select(
        "series",
        "month",
        gap=(pl.col('{"R",-1}') - pl.col('{"W",-1}')) * 100,
        noise=(pl.col('{"R",0}') - pl.col('{"R",1}')).abs() * 100,
    ).with_columns(lo=-pl.col("noise"), hi=pl.col("noise"))
    base = alt.Chart(data).encode(x=alt.X("month:O", title="Fold (test month)"))
    band = base.mark_area(color=ocf_theme.DATA_SKY_LIGHT, opacity=0.8, aria=False).encode(  # ty: ignore[unresolved-attribute]
        y=alt.Y("lo:Q", title="R minus W CRPS (points; negative favours R)"), y2="hi:Q"
    )
    dots = base.mark_line(point=True, color=ocf_theme.BRAND_ORANGE, aria=False).encode(y="gap:Q")  # ty: ignore[unresolved-attribute]
    zero = alt.Chart(pl.DataFrame({"y": [0.0]})).mark_rule(color="#666666").encode(y="y:Q")  # ty: ignore[unresolved-attribute]
    return (
        alt.layer(band, zero, dots, data=data)
        .properties(width=WIDTH - 80, height=170)
        .facet(row=alt.Row("series:N", title=None))
        .properties(
            title=alt.Title(
                "Arm R minus arm W, CRPS over 13 levels, per fold",
                subtitle=[
                    "Line: two-seed average difference. Shaded band: plus or minus arm R's own",
                    "seed 0 against seed 1 gap in the same fold. Grey rule: no difference.",
                ],
            )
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


def forecast_examples(*, month: str, capacity: dict[int, float]) -> alt.TopLevelMixin:
    """Return figure (c): a day-ahead window and a 14-day forecast per series, R and W."""
    observed = pl.read_parquet(
        mine.observed_path(arm="R"), columns=["time_series_id", "valid_time", "power"]
    )
    observed = observed.with_columns(pl.col("time_series_id").cast(pl.Int32))
    panels = []
    for series in (mine.SERIES_28, mine.SERIES_27):
        for arm in mine.ARMS:
            table = forecasts(arm=arm, month=month).filter(pl.col("time_series_id") == series)
            origin = table["power_fcst_init_time"].min()
            start = origin + timedelta(hours=3)  # ty: ignore[unsupported-operator]
            sign = -1.0 if arm == "W" and series == mine.SERIES_28 else 1.0
            one = table.filter(
                pl.col("power_fcst_init_time") == origin,
                pl.col("valid_time") >= start,
                pl.col("valid_time") < start + timedelta(days=14),
            ).with_columns(pl.col("q05", "q50", "q95") * capacity[series])
            truth = observed.filter(
                pl.col("time_series_id") == series,
                pl.col("valid_time") >= start,
                pl.col("valid_time") < start + timedelta(days=14),
            ).with_columns(power=pl.col("power") * sign)
            for span, days in (("Day ahead", 1), ("14 days", 14)):
                end = start + timedelta(days=days)
                f = one.filter(pl.col("valid_time") < end)
                t = truth.filter(pl.col("valid_time") < end)
                label = f"{SERIES_LABEL[series]}, arm {arm}" + (
                    " (wrong sign, as arm W sees it)" if sign < 0 else ""
                )
                band = (
                    alt.Chart(f)  # ty: ignore[unresolved-attribute]
                    .mark_area(
                        color=SYSTEMS[next(s for s in SYSTEMS if f"Arm {arm}" in s)],
                        opacity=0.25,
                        aria=False,
                    )
                    .encode(
                        x=alt.X("valid_time:T", title=None),
                        y=alt.Y("q05:Q", title="MW"),
                        y2="q95:Q",
                    )
                )
                median = (
                    alt.Chart(f)  # ty: ignore[unresolved-attribute]
                    .mark_line(
                        color=SYSTEMS[next(s for s in SYSTEMS if f"Arm {arm}" in s)], aria=False
                    )
                    .encode(x="valid_time:T", y="q50:Q")
                )
                obs = (
                    alt.Chart(t)  # ty: ignore[unresolved-attribute]
                    .mark_line(color="#222222", strokeWidth=1, aria=False)
                    .encode(x="valid_time:T", y="power:Q")
                )
                panels.append(
                    alt.layer(band, median, obs).properties(
                        width=WIDTH - 80, height=110, title=f"{label}: {span.lower()}"
                    )
                )
    return alt.vconcat(*panels).properties(
        title=alt.Title(
            f"Forecasts from the first origin of the {month} fold against the observed power",
            subtitle=[
                "Shaded: 5% to 95% quantiles. Coloured line: median. Black line: observed",
                "power (uncleaned). Two-seed average where both seeds are stored.",
            ],
        )
    )


def loss_histories(*, month: str, seed: int) -> alt.TopLevelMixin:
    """Return figure (d): training and validation loss by epoch per arm, stored epoch marked."""
    rows, best = [], []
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
        for e in body["epochs"]:
            rows += [
                {"arm": f"Arm {arm}", "epoch": e["epoch"], "loss": e["train"], "kind": "Training"},
                {"arm": f"Arm {arm}", "epoch": e["epoch"], "loss": e["val"], "kind": "Validation"},
            ]
        best.append({"arm": f"Arm {arm}", "epoch": body["best_epoch"]})
    data, marks = pl.DataFrame(rows), pl.DataFrame(best)
    line = (
        alt.Chart(data)  # ty: ignore[unresolved-attribute]
        .mark_line(point=True, aria=False)
        .encode(
            x=alt.X("epoch:Q", title="Epoch"),
            y=alt.Y(
                "loss:Q",
                title="Negative log-likelihood (smaller is better)",
                scale=alt.Scale(zero=False),
            ),
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(
                    domain=["Training", "Validation"],
                    range=[ocf_theme.DATA_BLUE, ocf_theme.BRAND_ORANGE],
                ),
                title=None,
                legend=alt.Legend(orient="top"),
            ),
        )
    )
    rule = alt.Chart(marks).mark_rule(color="#666666", strokeDash=[4, 3]).encode(x="epoch:Q")  # ty: ignore[unresolved-attribute]
    return (
        alt.layer(line, rule)
        .properties(width=WIDTH - 80, height=150)
        .facet(row=alt.Row("arm:N", title=None), data=data)
        .properties(
            title=alt.Title(
                f"Fine-tuning loss of the {month} fold, seed {seed}",
                subtitle=["Dashed rule: the epoch of the stored weights (lowest validation loss)."],
            )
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
        chart=forecast_examples(month=args.month, capacity=capacity),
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
