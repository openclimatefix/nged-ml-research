"""Experiment 749: the write-up's figures, as optimised SVG files (CPU, read only).

Reads the experiment root (`E00749_ROOT`, or the data folder): `scores/{rows}/contrasts.json`, each
arm's 13-level forecasts and loss histories, experiment 740's stored arm R forecasts, and the
observed power. Writes into `docs/ml-experiments/00749-gsp-weather-over-the-served-area/` (or
`--out`), each run through `npx svgo@4 --multipass --precision=1 --final-newline`:

- `headline_contrast.svg`: A minus P CRPS with its interval for C0, C1, C2, the midday band, and
  the placebo check (P minus experiment 740's arm R);
- `forecast_examples.svg`: per series, the day-ahead window and the full 14 days from the first
  origin of a winter fold and of a summer fold, arms A and P (one seed) and arm R (same seed);
- `loss_histories.svg`: training and validation loss by epoch, fine-tuning, one fold and seed per
  arm, with the stored epoch marked.

Series 27 and 28 are grid supply points (substations), not generators, so the charts name them and
put calendar dates on the axes.

Usage: python e00749_figures.py [--rows {test|validation}] [--month 2026-01]
    [--summer-month 2026-07] [--seed 0] [--out DIR] [--smoke]
"""

import argparse
import json
import subprocess
from datetime import timedelta
from pathlib import Path
from typing import Any, Final

import altair as alt
import e00748_common as c748  # ty: ignore[unresolved-import]
import e00749_common as k
import polars as pl
from plotting import ocf_theme  # registers and enables the OCF theme

WIDTH: Final[int] = 680
DOCS: Final[Path] = k.REPO_DIR / "docs" / "ml-experiments" / k.NAME
SERIES_LABEL: Final[dict[int, str]] = {
    k.SERIES_28: "Series 28 (Bicker Fen, D1)",
    k.SERIES_27: "Series 27 (Walpole, D6)",
}
SYSTEMS: Final[dict[str, str]] = {
    "Arm A (NESO-region weather)": ocf_theme.BRAND_ORANGE,
    "Arm P (home-cell placebo)": ocf_theme.DATA_BLUE,
    "Arm R (experiment 740)": ocf_theme.DATA_GREEN,
}
ARM_LABEL: Final[dict[str, str]] = dict(zip(("A", "P", "R"), SYSTEMS, strict=True))
KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--month", default="2026-01")
    parser.add_argument("--summer-month", default="2026-07")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.out is None:
        args.out = k.experiment_root() / "figures" if args.smoke else DOCS
    if args.smoke:
        args.month = args.summer_month = k.SMOKE_MONTH
    return args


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
    if path.stat().st_size > 500_000:
        msg = f"{path} is over 500 KB"
        raise k.BuildError(msg)
    print("wrote", path, flush=True)


def headline(*, result: dict[str, Any]) -> alt.TopLevelMixin:
    """Return the headline chart: each contrast's point and interval, with the 0.10 threshold."""
    rows = [
        ("C0: both GSPs (verdict, 95%)", result["C0"]),
        ("C1: series 28, Bicker Fen (97.5%)", result["C1"]),
        ("C2: series 27, Walpole (97.5%)", result["C2"]),
        ("Midday 09-15 UTC, both GSPs (95%)", result["midday"]["None"]),
    ]
    if "placebo_P_minus_R" in result:
        rows.append(("Placebo check: P minus arm R (95%)", result["placebo_P_minus_R"]))
    data = pl.DataFrame(
        [
            {"contrast": n, "point": c["difference"], "lower": c["lower"], "upper": c["upper"]}
            for n, c in rows
        ]
    )
    order = [n for n, _ in rows]
    y = alt.Y("contrast:N", sort=order, title=None)
    bars = (
        alt.Chart(data)  # ty: ignore[unresolved-attribute]
        .mark_rule(strokeWidth=3, color=ocf_theme.DATA_BLUE)
        .encode(
            y=y,
            x=alt.X("lower:Q", title="CRPS difference (points of capacity; negative favours A)"),
            x2="upper:Q",
        )
    )
    dots = (
        alt.Chart(data)  # ty: ignore[unresolved-attribute]
        .mark_circle(size=90, color=ocf_theme.BRAND_ORANGE, opacity=1, aria=False)
        .encode(y=y, x="point:Q")
    )
    refs = pl.DataFrame(
        {"x": [0.0, -0.10, 0.10], "label": ["no difference", "-0.10 threshold", "+0.10"]}
    )
    rules = alt.Chart(refs).mark_rule(color=ocf_theme.TEXT, strokeDash=[4, 3]).encode(x="x:Q")  # ty: ignore[unresolved-attribute]
    return alt.layer(rules, bars, dots).properties(
        width=WIDTH - 260,
        height=34 * len(rows),
        title=alt.Title(
            f"Arm A minus arm P: CRPS over 13 delivery levels ({result['verdict']})",
            subtitle=[
                "Dot: mean over seed pairs. Line: paired month-block bootstrap interval.",
                "Dashed: 0 and +/-0.10.",
            ],
        ),
    )


def forecasts(*, arm: str, month: str, seed: int, rows: str) -> pl.DataFrame:
    """Return one arm's 13-level forecast of a fold and seed (arm R: experiment 740's file)."""
    if arm == "R":
        path = c748.PREDS / f"{month}_s{seed}.parquet"
    else:
        suffix = "_val" if rows == "validation" else ""
        path = (
            k.arm_root(arm=arm)  # ty: ignore[invalid-argument-type]
            / "work"
            / "gsp"
            / f"seed_preds13{suffix}"
            / "K_LG35_B1"
            / f"{month}_s{seed}.parquet"
        )  # ty: ignore[invalid-argument-type]
    return pl.read_parquet(path).with_columns(
        pl.col("time_series_id").cast(pl.Int32), arm=pl.lit(ARM_LABEL[arm])
    )


def forecast_panel(
    *, table: pl.DataFrame, truth: pl.DataFrame, days: int, title: str
) -> alt.LayerChart | alt.FacetChart:
    """Return one panel: every arm's 5-95% band and median from the fold's first origin."""
    origin = table["power_fcst_init_time"].min()
    start = origin + timedelta(hours=3)  # ty: ignore[unsupported-operator]
    end = start + timedelta(days=days)
    f = table.filter(
        pl.col("power_fcst_init_time") == origin,
        pl.col("valid_time").is_between(start, end, closed="left"),
    )
    t = truth.filter(pl.col("valid_time").is_between(start, end, closed="left"))
    domain = [a for a in SYSTEMS if a in f["arm"].unique().to_list()]
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=domain, range=[SYSTEMS[a] for a in domain]),
        title=None,
        legend=alt.Legend(orient="top"),
    )
    axis = alt.Axis(format="%d %b %H:%M" if days == 1 else "%d %b", labelAngle=0)
    band = (
        alt.Chart(f)  # ty: ignore[unresolved-attribute]
        .mark_area(opacity=0.15, aria=False)
        .encode(
            x=alt.X("valid_time:T", title=None, axis=axis),
            y=alt.Y("q05:Q", title="MW"),
            y2="q95:Q",
            color=colour,
        )
    )
    median = alt.Chart(f).mark_line(aria=False).encode(x="valid_time:T", y="q50:Q", color=colour)  # ty: ignore[unresolved-attribute]
    obs = (
        alt.Chart(t)  # ty: ignore[unresolved-attribute]
        .mark_line(color="#222222", strokeWidth=1, aria=False)
        .encode(x="valid_time:T", y="observed_mw:Q")
    )
    return alt.layer(band, median, obs).properties(width=WIDTH - 80, height=120, title=title)


def forecast_examples(*, args: argparse.Namespace) -> alt.TopLevelMixin:
    """Return the example forecasts: day-ahead and 14 days, winter and summer, both GSPs."""
    truth = c748.load_truth() if args.rows == "test" else pl.DataFrame()
    panels = []
    for series in (k.SERIES_28, k.SERIES_27):
        cap = k.CAPACITY_MW[series]
        for month in dict.fromkeys((args.month, args.summer_month)):
            arms = ["A", "P"] + (["R"] if args.rows == "test" and not args.smoke else [])
            table = (
                pl.concat(
                    [
                        forecasts(arm=a, month=month, seed=args.seed, rows=args.rows).select(
                            *KEYS, "q05", "q50", "q95", "arm"
                        )
                        for a in arms
                    ]
                )
                .filter(pl.col("time_series_id") == series)
                .with_columns(pl.col("q05", "q50", "q95") * cap)
            )
            t = (
                truth.filter(pl.col("time_series_id") == series).with_columns(
                    observed_mw=pl.col("observed") * cap
                )
                if truth.height
                else pl.DataFrame(
                    {"valid_time": [], "observed_mw": []},
                    schema={"valid_time": pl.Datetime("us", "UTC"), "observed_mw": pl.Float64},
                )
            )
            for days, name in ((1, "day ahead"), (14, "14 days")):
                panels.append(
                    forecast_panel(
                        table=table,
                        truth=t,
                        days=days,
                        title=f"{SERIES_LABEL[series]}, {month} fold, {name}",
                    )
                )
    return alt.vconcat(*panels, spacing=24).properties(
        title=alt.Title(
            f"Forecasts from the first origin of a winter and a summer fold, seed {args.seed}",
            subtitle=[
                "Shaded: 5% to 95% quantiles. Coloured line: median.",
                "Black: cleaned observed power.",
            ],
        )
    )


def loss_histories(*, month: str, seed: int) -> alt.TopLevelMixin:
    """Return the fine-tuning loss by epoch per arm, with the stored epoch marked."""
    panels = []
    for arm in k.ARMS:
        path = (
            k.arm_root(arm=arm)
            / "work"
            / "gsp"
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
                x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1, format="d")),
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
            )
        )
        rule = (
            alt.Chart(pl.DataFrame({"epoch": [body["best_epoch"]]}))  # ty: ignore[unresolved-attribute]
            .mark_rule(color="#333333", strokeDash=[5, 3], strokeWidth=2)
            .encode(x="epoch:Q")
        )
        panels.append(
            alt.layer(line, rule).properties(width=WIDTH - 80, height=150, title=f"Arm {arm}")
        )
    return alt.vconcat(*panels).properties(
        title=alt.Title(
            f"Fine-tuning loss of the {month} fold, seed {seed}",
            subtitle=[
                "Training: recency-weighted negative log-likelihood (NLL), dropout on. Validation:",
                "unweighted NLL. Dashed rule: the epoch of the stored weights.",
            ],
        )
    )


def main() -> None:
    """Draw and save every figure."""
    args = parse_args()
    result = json.loads((k.experiment_root() / "scores" / args.rows / "contrasts.json").read_text())
    save(chart=headline(result=result), out=args.out, name="headline_contrast")
    save(chart=forecast_examples(args=args), out=args.out, name="forecast_examples")
    save(
        chart=loss_histories(month=args.month, seed=args.seed), out=args.out, name="loss_histories"
    )


if __name__ == "__main__":
    main()
