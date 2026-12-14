"""Experiment 798: print every number the write-up quotes, and draw its figures.

The report reads only what `e00798_score.py` and the chains wrote: `scores/*.json`,
`scores/*.parquet`, the chains' `predictions.parquet` and `losses.json`, and the time log. It
prints the contrasts, the verdict, the tails, the checks, and the GPU hours. It draws, under
`figures/`:

- `arms_and_contrasts.svg`: each arm's 24-month MAE, and each planned contrast with its interval;
- `monthly_difference.svg`: the monthly MAE of P minus K1 and of P minus L, with the seed range;
- `monthly_mean_error.svg`: each arm's mean error (forecast minus measured) by month;
- `losses.svg`: each arm's training and held-out loss against the epoch, one panel per step;
- `forecast_day.svg` and `forecast_week.svg`: a day and a week of national demand against the
  K1 and P median forecasts, with P's 10% to 90% band.

Run every SVG through `npx svgo@4 --multipass --precision=1 --final-newline` before committing.
Run it with the folders of `e00798_paths.py` on `PYTHONPATH`.
"""

import json
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Final

import altair as alt
import polars as pl
from e00779_report import top_legend
from e00798_score import (
    K1_STORED_SETTINGS,
    ORIGIN,
    THRESHOLD_MW,
    k1_location,
    national_rows,
    read_all,
)
from e00798_settings import FRANCE_798
from plotting.ocf_theme import (
    BLACK_1,
    BRAND_ORANGE,
    BRAND_ORANGE_LIGHT,
    DATA_BLUE,
    DATA_GREEN,
    DATA_PURPLE,
)
from studies.charts import CONTENT_WIDTH_PX

ROOT_NAME: Final[str] = "ml-experiments/00798-france-era5-cams-pretraining-of-k1"
ARMS: Final[tuple[str, ...]] = ("k1", "l", "p", "placebo")
ARM_NAMES: Final[dict[str, str]] = {
    "k1": "K1 (no extra training)",
    "l": "L (ENS step with a 120-epoch cap)",
    "p": "P (pre-trained on ERA5 and CAMS)",
    "placebo": "Placebo (pre-trained on another year's weather)",
}
ARM_COLOURS: Final[dict[str, str]] = {
    "k1": BRAND_ORANGE,
    "l": DATA_BLUE,
    "p": DATA_GREEN,
    "placebo": DATA_PURPLE,
}
CONTRAST_NAMES: Final[dict[str, str]] = {
    "C1_p_minus_k1": "C1: P minus K1",
    "C2_p_minus_l": "C2: P minus L",
    "C3_p_minus_placebo": "C3: P minus placebo",
    "C4_l_minus_k1": "C4: L minus K1",
    "placebo_minus_k1": "Placebo minus K1",
}
PANEL_HEIGHT_PX: Final[int] = 170
WIDTH_PX: Final[int] = CONTENT_WIDTH_PX - 90
BAND_OPACITY: Final[float] = 0.35
ACTUAL_NAME: Final[str] = "Measured demand"
LOSS_MONTH: Final[str] = "2025-07"
FORECAST_WEEK_START: Final[date] = date(2025, 1, 13)
FORECAST_DAY: Final[date] = date(2025, 1, 15)


def data_root() -> Path:
    """Return experiment 798's data folder."""
    return (
        Path(os.environ["DATA_PATH_INTERNAL"])
        / "ml-experiments"
        / "00798-france-era5-cams-pretraining-of-k1"
    )


def print_numbers(*, root: Path) -> None:
    """Print the contrasts, verdict, tails, and checks the page quotes."""
    scores = root / "scores"
    final = json.loads((scores / "final.json").read_text())
    for name, result in final["contrasts"].items():
        print(
            f"{name}: {result['estimate']:.1f} MW; bootstrap [{result['bootstrap_lower']:.1f}, "
            f"{result['bootstrap_upper']:.1f}]; t [{result['t_lower']:.1f}, "
            f"{result['t_upper']:.1f}]; arm means {result['treatment_mean']:.1f} and "
            f"{result['reference_mean']:.1f}"
        )
    sens = final["c1_on_non_screen_months"]
    print(
        f"C1 on the non-screen months: {sens['estimate']:.1f} MW; bootstrap "
        f"[{sens['bootstrap_lower']:.1f}, {sens['bootstrap_upper']:.1f}]; t "
        f"[{sens['t_lower']:.1f}, {sens['t_upper']:.1f}]; blocks {sens['blocks']}"
    )
    print("Verdict:", json.loads((scores / "verdict.json").read_text()))
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250, float_precision=3):
        for name in ("metrics", "coldest_tenth", "median_minus_mean", "epoch_limit_shares"):
            print(f"\n== {name} ==")
            print(pl.read_parquet(scores / f"{name}.parquet"))
        print("\n== initial_val: mean by arm ==")
        print(
            pl.read_parquet(scores / "initial_val.parquet")
            .group_by("arm")
            .agg(pl.col("initial_val").mean())
        )
    log = pl.read_ndjson(root / "logs" / "time_log.jsonl")
    gpu = log.filter(pl.col("device") == "cuda")
    print(
        f"\nTime log: {len(log)} jobs, {len(gpu)} on cuda, {gpu['seconds'].sum() / 3600:.2f} "
        f"GPU-process-hours; nonzero exit codes: {log.filter(pl.col('exit_code') != 0).height}"
    )


def loss_records(*, root: Path) -> pl.DataFrame:
    """Read the loss history of every arm, for the first screen month and seed 0."""
    records = []
    for arm in ARMS:
        base = k1_location(root=root)[1] if arm == "k1" else root
        path = base / "chains" / arm / LOSS_MONTH / "s0" / "losses.json"
        if not path.exists():
            continue
        for step, entry in json.loads(path.read_text()).items():
            for epoch in entry["log"]:
                for kind, key in (("training", "train_loss"), ("held-out weeks", "val_nll")):
                    records.append(
                        {
                            "arm": arm,
                            "step": step,
                            "epoch": int(epoch["epoch"]),
                            "kind": kind,
                            "loss": float(epoch[key]),
                            "kept": int(epoch["epoch"]) == entry["best_epoch"],
                        }
                    )
    return pl.DataFrame(records)


def first_epoch_table(*, root: Path) -> pl.DataFrame:
    """Return each arm's mean held-out loss at the first epoch of the ENS step, over all chains."""
    rows = []
    for arm in ("l", "p", "placebo"):
        for path in sorted((root / "chains" / arm).glob("*/s*/losses.json")):
            entry = json.loads(path.read_text())["ens"]
            rows.append({"arm": arm, "first": entry["log"][0]["val_nll"]})
    return pl.DataFrame(rows).group_by("arm").agg(mean_first_epoch_val=pl.col("first").mean())


def losses_chart(*, root: Path) -> alt.VConcatChart:
    """Return each arm's loss curves against the epoch, one panel per step."""
    frame = loss_records(root=root)
    arms = [arm for arm in ARMS if arm in frame["arm"].unique().to_list()]
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=arms, range=[ARM_COLOURS[arm] for arm in arms]),
        legend=top_legend(symbolType="stroke"),
    )
    dash = alt.StrokeDash(
        "kind:N",
        scale=alt.Scale(domain=["training", "held-out weeks"], range=[[1, 0], [5, 3]]),
        legend=top_legend(symbolType="stroke", symbolStrokeColor=BLACK_1, symbolDash=[5, 3]),
    )
    panels = []
    for step in ("pretrain", "ens", "finetune"):
        rows = frame.filter(pl.col("step") == step)
        if rows.is_empty():
            continue
        lines = alt.Chart(rows, mark=alt.MarkDef(type="line", strokeWidth=1.5)).encode(
            x=alt.X("epoch:Q", title="Epoch"),
            y=alt.Y("loss:Q", title="Loss (negative log-likelihood)", scale=alt.Scale(zero=False)),
            color=colour,
            strokeDash=dash,
            detail="kind:N",
        )
        kept = alt.Chart(
            rows.filter(pl.col("kept") & (pl.col("kind") == "held-out weeks")).with_columns(
                marker=pl.lit("stored epoch")
            ),
            mark=alt.MarkDef(type="point", filled=True, size=50),
        ).encode(
            x="epoch:Q",
            y="loss:Q",
            color=alt.Color("arm:N", scale=alt.Scale(domain=arms), legend=None),
            shape=alt.Shape(
                "marker:N",
                scale=alt.Scale(domain=["stored epoch"], range=["circle"]),
                legend=top_legend(symbolFillColor=BLACK_1),
            ),
        )
        panels.append(
            alt.layer(lines, kept).properties(
                title=f"Step: {step}", width=WIDTH_PX, height=PANEL_HEIGHT_PX
            )
        )
    return alt.vconcat(*panels).properties(
        title=alt.TitleParams(
            text="Training loss (solid) and held-out loss (dashed) of each arm (smaller is better)",
            subtitle=[
                f"Test month {LOSS_MONTH}, seed 0. Dashed lines are the held-out weeks of the",
                "fold's training window, scored without the knot penalty.",
                "The dot marks the stored epoch.",
            ],
            anchor="start",
        )
    )


def arms_and_contrasts_chart(*, root: Path, losses: pl.DataFrame) -> alt.VConcatChart:
    """Return each arm's MAE, and each contrast with its bootstrap interval."""
    final = json.loads((root / "scores" / "final.json").read_text())
    mae = (
        losses.filter(pl.col("origin") == ORIGIN)
        .group_by("system")
        .agg(mae=pl.col("ae").mean())
        .with_columns(name=pl.col("system").replace_strict(ARM_NAMES))
    )
    names = [ARM_NAMES[arm] for arm in ARMS]
    top = (
        alt.Chart(mae, mark=alt.MarkDef(type="point", filled=True, size=90))
        .encode(
            x=alt.X("mae:Q", title="MAE of the median forecast (MW; smaller is better)"),
            y=alt.Y("name:N", sort=names, title=None, axis=alt.Axis(labelLimit=0)),
            color=alt.Color(
                "name:N",
                scale=alt.Scale(domain=names, range=[ARM_COLOURS[a] for a in ARMS]),
                legend=None,
            ),
        )
        .properties(width=WIDTH_PX, height=110, title="Each arm's error over the 24 test months")
    )
    contrast = pl.DataFrame(
        [
            {
                "name": CONTRAST_NAMES[key],
                "estimate": result["estimate"],
                "low": result["bootstrap_lower"],
                "high": result["bootstrap_upper"],
            }
            for key, result in final["contrasts"].items()
        ]
    )
    order = [CONTRAST_NAMES[key] for key in final["contrasts"]]
    bars = alt.Chart(contrast, mark=alt.MarkDef(type="rule", strokeWidth=2)).encode(
        x="low:Q",
        x2="high:Q",
        y=alt.Y("name:N", sort=order, title=None, axis=alt.Axis(labelLimit=0)),
    )
    points = alt.Chart(contrast, mark=alt.MarkDef(type="point", filled=True, size=60)).encode(
        x=alt.X(
            "estimate:Q",
            title="Difference in MAE (MW; below zero means the first arm is better)",
        ),
        y=alt.Y("name:N", sort=order, title=None, axis=alt.Axis(labelLimit=0)),
    )
    rules = pl.DataFrame(
        {
            "x": [0.0, -THRESHOLD_MW],
            "label": ["same error (zero)", f"-{THRESHOLD_MW:.0f} MW threshold"],
        }
    )
    rule_layer = alt.Chart(rules, mark=alt.MarkDef(type="rule", color=BLACK_1)).encode(
        x="x:Q",
        strokeDash=alt.StrokeDash(
            "label:N",
            scale=alt.Scale(domain=rules["label"].to_list(), range=[[6, 3], [1, 3]]),
            legend=top_legend(symbolType="stroke", symbolStrokeColor=BLACK_1),
        ),
    )
    bottom = alt.layer(rule_layer, bars, points).properties(
        width=WIDTH_PX,
        height=150,
        title="Planned contrasts: dots are estimates, bars are 98.75% bootstrap intervals",
    )
    return alt.vconcat(top, bottom).properties(
        title=alt.TitleParams(
            text="Pre-training on ERA5 and CAMS lowered the error; the placebo raised it",
            subtitle=["French national demand, 08:00 UTC origin, three seeds, 24 test months."],
            anchor="start",
        )
    )


def monthly_difference_chart(*, root: Path) -> alt.LayerChart | alt.FacetChart:
    """Return the monthly MAE of P minus K1 and of P minus L, with the seed range."""
    monthly = pl.read_parquet(root / "scores" / "monthly_mae.parquet")
    wide = monthly.pivot(on="system", index=["month", "seed"], values="mae_mw")
    long = pl.concat(
        [
            wide.select(
                "month",
                "seed",
                difference=pl.col("p") - pl.col(ref),
                name=pl.lit(f"P minus {name}"),
            )
            for ref, name in (("k1", "K1"), ("l", "L"))
        ]
    )
    summary = long.group_by("month", "name").agg(
        mean=pl.col("difference").mean(),
        low=pl.col("difference").min(),
        high=pl.col("difference").max(),
    )
    names = ["P minus K1", "P minus L"]
    colour = alt.Color(
        "name:N",
        scale=alt.Scale(domain=names, range=[DATA_GREEN, DATA_BLUE]),
        legend=top_legend(symbolType="stroke"),
    )
    band = alt.Chart(summary, mark=alt.MarkDef(type="area", opacity=BAND_OPACITY)).encode(
        x=alt.X("month:O", title="Test month", axis=alt.Axis(labelAngle=-90)),
        y=alt.Y("low:Q", title="Difference in MAE (MW; below zero is better for P)"),
        y2="high:Q",
        color=colour,
    )
    line = alt.Chart(summary, mark=alt.MarkDef(type="line", point=True)).encode(
        x="month:O", y="mean:Q", color=colour
    )
    zero = alt.Chart(
        pl.DataFrame({"y": [0.0]}), mark=alt.MarkDef(type="rule", strokeDash=[5, 4])
    ).encode(y="y:Q")
    return alt.layer(band, line, zero).properties(
        width=WIDTH_PX,
        height=PANEL_HEIGHT_PX + 40,
        title=alt.TitleParams(
            text="P beat K1 and L in most months",
            subtitle=[
                "Monthly MAE of P minus the reference arm. Lines are the mean of three seeds,",
                "bands the lowest to highest seed; the dashed line marks equal error.",
            ],
            anchor="start",
        ),
    )


def monthly_mean_error_chart(*, root: Path) -> alt.Chart:
    """Return each arm's mean error by month, averaged over seeds."""
    monthly = (
        pl.read_parquet(root / "scores" / "monthly_mae.parquet")
        .group_by("system", "month")
        .agg(mean_error=pl.col("mean_error_mw").mean())
        .with_columns(name=pl.col("system").replace_strict(ARM_NAMES))
    )
    names = [ARM_NAMES[arm] for arm in ARMS]
    return (
        alt.Chart(monthly, mark=alt.MarkDef(type="line", point=True))
        .encode(
            x=alt.X("month:O", title="Test month", axis=alt.Axis(labelAngle=-90)),
            y=alt.Y("mean_error:Q", title="Mean error (MW; forecast minus measured)"),
            color=alt.Color(
                "name:N",
                scale=alt.Scale(domain=names, range=[ARM_COLOURS[a] for a in ARMS]),
                legend=top_legend(symbolType="stroke"),
            ),
        )
        .properties(
            width=WIDTH_PX,
            height=PANEL_HEIGHT_PX + 40,
            title=alt.TitleParams(
                text="Mean error by month: positive means the forecast was too high",
                subtitle=["Mean of three seeds per month."],
                anchor="start",
            ),
        )
    )


def forecast_chart(
    *, losses: pl.DataFrame, start: date, days: int, title: str
) -> alt.LayerChart | alt.FacetChart:
    """Return measured demand against K1's and P's median forecasts at seed 0."""
    window = losses.filter(
        (pl.col("seed") == 0)
        & pl.col("system").is_in(["k1", "p"])
        & pl.col("local_date").is_between(start, start + timedelta(days=days - 1))
    ).with_columns(gw=(pl.col("q50") / 1000).cast(pl.Float64))
    p_rows = window.filter(pl.col("system") == "p")
    actual = p_rows.select("time", gw=pl.col("actual_mw") / 1000).with_columns(
        name=pl.lit(ACTUAL_NAME)
    )
    lines = window.select("time", "gw", name=pl.col("system").replace_strict(ARM_NAMES))
    names = [ACTUAL_NAME, ARM_NAMES["k1"], ARM_NAMES["p"]]
    band_name = "P 10% to 90%"
    band = alt.Chart(
        p_rows.with_columns(
            low=pl.col("q10") / 1000, high=pl.col("q90") / 1000, band=pl.lit(band_name)
        ),
        mark=alt.MarkDef(type="area", opacity=BAND_OPACITY),
    ).encode(
        x="time:T",
        y="low:Q",
        y2="high:Q",
        fill=alt.Fill(
            "band:N",
            scale=alt.Scale(domain=[band_name], range=[BRAND_ORANGE_LIGHT]),
            legend=top_legend(symbolType="square", symbolOpacity=BAND_OPACITY),
        ),
    )
    line = alt.Chart(pl.concat([actual, lines]), mark=alt.MarkDef(type="line")).encode(
        x=alt.X("time:T", title="Time (UTC)"),
        y=alt.Y("gw:Q", title="National demand (GW)", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "name:N",
            scale=alt.Scale(domain=names, range=[BLACK_1, BRAND_ORANGE, DATA_GREEN]),
            legend=top_legend(symbolType="stroke"),
        ),
    )
    return alt.layer(band, line).properties(
        width=WIDTH_PX,
        height=PANEL_HEIGHT_PX + 60,
        title=alt.TitleParams(
            text=title,
            subtitle=[
                "Forecasts made at 08:00 UTC the day before; seed 0.",
                "The band is P's 10% to 90% quantiles.",
            ],
            anchor="start",
        ),
    )


def main() -> None:
    """Print the numbers and draw the figures."""
    root = data_root()
    print_numbers(root=root)
    print("\n== first-epoch held-out loss of the ENS step, mean over chains ==")
    print(first_epoch_table(root=root))
    national = national_rows(settings=K1_STORED_SETTINGS, sealed=False)
    losses = read_all(root=root, months=list(FRANCE_798.country.dev_months), national=national)
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    charts: dict[str, Any] = {
        "arms_and_contrasts": arms_and_contrasts_chart(root=root, losses=losses),
        "monthly_difference": monthly_difference_chart(root=root),
        "monthly_mean_error": monthly_mean_error_chart(root=root),
        "losses": losses_chart(root=root),
        "forecast_day": forecast_chart(
            losses=losses,
            start=FORECAST_DAY,
            days=1,
            title=f"One day of French national demand and its day-ahead forecasts ({FORECAST_DAY})",
        ),
        "forecast_week": forecast_chart(
            losses=losses,
            start=FORECAST_WEEK_START,
            days=7,
            title=f"A week of French national demand from {FORECAST_WEEK_START} and its forecasts",
        ),
    }
    for name, chart in charts.items():
        chart.save(str(figures / f"{name}.svg"))
    print(f"\nWrote {sorted(charts)} to {figures}.")


if __name__ == "__main__":
    main()
