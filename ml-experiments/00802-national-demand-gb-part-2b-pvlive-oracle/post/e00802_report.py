"""Experiment 802: print every number the write-up quotes, and draw its figures.

Reads experiment 802's stored scores (`scores/*.parquet`, `scores/final.json`,
`scores/verdict.json`, `scores/screen.json`), its chains' loss logs, experiment 799's K1 loss
logs, and the PV_Live download, then prints the tables the page quotes and writes four SVG files:

- `contrasts.svg`: the planned contrasts with their intervals;
- `error_by_hour.svg`: MAE by UTC hour of K1, `K1-O`, `K1-Ns`, and NESO;
- `solar_weeks.svg`: a sunny and a cloudy summer week of demand, forecasts, and PV_Live output;
- `losses.svg`: training and validation loss of K1, `K1-O`, and `K1-Ns` for one fold and seed.

Run with `PYTHONPATH` from `e00802_paths.py` and `DATA_PATH_INTERNAL` set.
"""

import argparse
import json
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Final

import altair as alt
import polars as pl
from e00802_inputs import pv_live_hourly
from plotting.ocf_theme import (
    BLACK_1,
    BRAND_ORANGE,
    DATA_BLUE,
    DATA_GREEN,
    DATA_PURPLE,
    DATA_SKY,
)
from studies.charts import CONTENT_WIDTH_PX

FOLDER: Final[str] = "00802-national-demand-gb-part-2b-pvlive-oracle"
REFERENCE_FOLDER: Final[str] = "00799-national-demand-gb-part-2-k1-network"
ORIGIN: Final[str] = "09utc"
DAYLIGHT_HOURS: Final[range] = range(8, 18)
HOURS_PER_WEEK: Final[int] = 168
SUMMER_MONTHS: Final[tuple[int, ...]] = (5, 6, 7, 8)
PLOT_WIDTH_PX: Final[int] = CONTENT_WIDTH_PX - 90
PANEL_HEIGHT_PX: Final[int] = 170
LOSS_MONTH: Final[str] = "2025-07"
TRAIN_LABEL: Final[str] = "training (includes the penalty)"
VALID_LABEL: Final[str] = "validation (held-out weeks)"
STEP_NAMES: Final[dict[str, str]] = {"ens": "ensemble pre-training", "finetune": "fine-tuning"}
LOSS_FIRST_EPOCH: Final[dict[str, int]] = {"ens": 20, "finetune": 0}
HOUR_TICKS: Final[list[int]] = [0, 6, 12, 18]
LINE_WITH_DOT: Final[str] = "M-1,0L1,0M-0.3,0A0.3,0.3 0 1,1 0.3,0A0.3,0.3 0 1,1 -0.3,0Z"
"""A legend glyph of a line with a dot on it, matching a line mark drawn with points."""
SPACING_PX: Final[int] = 34
"""Space between stacked panels: more above a panel title than below it."""
SYSTEMS: Final[dict[str, tuple[str, str]]] = {
    "k1": ("K1", BRAND_ORANGE),
    "k1-o": ("K1-O (given PV_Live)", DATA_PURPLE),
    "k1-ns": ("K1-Ns (given NESO's solar forecast)", DATA_GREEN),
    "neso": ("NESO day-ahead forecast", DATA_SKY),
}
CONTRASTS: Final[dict[str, str]] = {
    "C1": "C1: K1-O minus K1",
    "C2": "C2: K1-O minus NESO",
    "C3": "C3: K1-Ns minus K1",
    "K1-O minus K1-L": "K1-O minus K1-L",
}


def top_legend(**symbol: Any) -> alt.Legend:
    """Return an untitled legend above the plot, with the glyph settings given."""
    return alt.Legend(orient="top", labelLimit=0, title=None, **symbol)


def bold_title(*, text: str, subtitle: list[str] | None = None) -> alt.TitleParams:
    """Return a bold, left-aligned title with a small gap below it."""
    return alt.TitleParams(
        text=text, subtitle=subtitle or [], anchor="start", fontWeight="bold", offset=6
    )


def read_json(*, path: Path) -> dict[str, Any]:
    """Return the JSON object at `path`."""
    return json.loads(path.read_text())


def section(*, title: str) -> None:
    """Print a heading."""
    print(f"\n=== {title} ===")


def print_headline(*, metrics: pl.DataFrame) -> None:
    """Print each system's all-hours scores."""
    section(title="All 29,925 hours: MAE and 11-quantile score by system")
    print(
        metrics.select("system", "hours", "seeds", "mae_mw", "nmae_pct", "mape_pct", "qs_11q_mw")
        .sort("mae_mw")
        .with_columns(pl.col(pl.Float64).round(2))
    )


def print_contrasts(*, final: dict[str, Any], verdict: dict[str, Any]) -> None:
    """Print each contrast with both intervals."""
    section(title="Planned contrasts (98.33% intervals, MW)")
    for name, entry in final["contrasts"].items():
        print(
            f"{name}: {entry['estimate']:.1f} MW; bootstrap [{entry['bootstrap_lower']:.1f}, "
            f"{entry['bootstrap_upper']:.1f}]; t [{entry['t_lower']:.1f}, {entry['t_upper']:.1f}]; "
            f"{entry['blocks']} blocks"
        )
    print(f"verdict {verdict['verdict']}")
    for key in (
        "gap_mw_measured",
        "share_of_plan_gap",
        "share_of_plan_gap_lower",
        "share_of_plan_gap_upper",
        "c1_daylight_share_of_k1_daylight_mae",
    ):
        print(f"{key}: {verdict[key]:.3f}")


def print_slices(*, slices: pl.DataFrame) -> None:
    """Print MAE by slice for the four systems of the headline."""
    section(title="MAE (MW) by slice")
    wide = (
        slices.filter(pl.col("system").is_in(list(SYSTEMS)))
        .select("slice", "system", "hours", "mae_mw")
        .pivot(on="system", index=["slice", "hours"], values="mae_mw")
        .with_columns(pl.col(pl.Float64).round(1))
    )
    print(wide)


def print_by_hour(*, by_hour: pl.DataFrame) -> None:
    """Print daylight MAE and the by-hour figures."""
    section(title="MAE (MW) by UTC hour")
    wide = (
        by_hour.filter(pl.col("system").is_in(list(SYSTEMS)))
        .pivot(on="system", index="utc_hour", values="mae_mw")
        .sort("utc_hour")
        .with_columns(pl.col(pl.Float64).round(0))
    )
    print(wide)
    daylight = by_hour.filter(pl.col("utc_hour").is_in(list(DAYLIGHT_HOURS)))
    print(
        daylight.filter(pl.col("system").is_in(list(SYSTEMS)))
        .group_by("system")
        .agg(daylight_mae=(pl.col("mae_mw") * pl.col("hours")).sum() / pl.col("hours").sum())
        .sort("daylight_mae")
    )


def print_regional(*, regional: pl.DataFrame) -> None:
    """Print each series' MAE for K1 and K1-O."""
    section(title="MAE (MW) by series, K1 and K1-O")
    wide = (
        regional.filter(pl.col("system").is_in(["k1", "k1-o", "k1-ns"]))
        .pivot(on="system", index="series_id", values="mae_mw")
        .with_columns(change_pct=(pl.col("k1-o") / pl.col("k1") - 1) * 100)
        .with_columns(pl.col(pl.Float64).round(1))
    )
    print(wide)


def seed_mean_ae(*, rows: pl.DataFrame, system: str) -> pl.DataFrame:
    """Return the seed-mean absolute error of each row of the system."""
    return (
        rows.filter((pl.col("origin") == ORIGIN) & (pl.col("system") == system))
        .group_by("time", "month")
        .agg(ae=pl.col("ae").mean())
    )


def print_months_and_seeds(*, rows: pl.DataFrame) -> None:
    """Print how many of the 41 months and 3 seeds show the gain."""
    section(title="C1 by month and by seed (MW)")
    k1 = seed_mean_ae(rows=rows, system="k1")
    oracle = seed_mean_ae(rows=rows, system="k1-o")
    joined = (
        k1.join(oracle, on=["time", "month"], suffix="_o")
        .group_by("month")
        .agg(c1=(pl.col("ae_o") - pl.col("ae")).mean())
    )
    print(f"months with C1 below zero: {joined.filter(pl.col('c1') < 0).height} of {joined.height}")
    print(f"months with C1 below -51 MW: {joined.filter(pl.col('c1') < -51).height}")
    print(joined.sort("c1").head(3).with_columns(pl.col("c1").round(1)))
    print(joined.sort("c1").tail(3).with_columns(pl.col("c1").round(1)))
    by_seed = (
        rows.filter((pl.col("origin") == ORIGIN) & pl.col("system").is_in(["k1", "k1-o"]))
        .group_by("system", "seed")
        .agg(mae=pl.col("ae").mean())
        .pivot(on="system", index="seed", values="mae")
        .with_columns(c1=pl.col("k1-o") - pl.col("k1"))
        .sort("seed")
    )
    print(by_seed.with_columns(pl.col(pl.Float64).round(1)))


def print_screen(*, screen: dict[str, Any]) -> None:
    """Print the interim screen's controls."""
    section(title="Interim screen (4 months): positive control and placebo")
    control = screen["positive_control"]
    print(f"daylight pooled MAE: {control['pooled_mae_mw']}")
    for month, entry in control["by_month_mae_mw"].items():
        print(f"{month}: K1 {entry['k1']:.0f}, K1-O {entry['k1-o']:.0f}")
    placebo = screen["placebo"]
    print(
        f"placebo K1-Op minus K1: {placebo['estimate']:.1f} MW "
        f"({placebo['share_of_k1_mae']:.1%} of K1's MAE); bootstrap "
        f"[{placebo['bootstrap_lower']:.1f}, {placebo['bootstrap_upper']:.1f}]; "
        f"t [{placebo['t_lower']:.1f}, {placebo['t_upper']:.1f}]"
    )


def print_training(*, root: Path, reference: Path) -> None:
    """Print each fitted arm's stored epochs, averaged over the chains."""
    section(title="Stored epochs (mean over chains) and total GPU time")
    for arm, base in (("k1-o", root), ("k1-ns", root), ("k1", reference)):
        epochs: dict[str, list[int]] = {"ens": [], "finetune": []}
        for path in sorted((base / "chains" / arm).glob("*/s*/losses.json")):
            for step, entry in read_json(path=path).items():
                epochs[step].append(int(entry["best_epoch"]))
        print(
            arm,
            {step: round(sum(v) / len(v), 1) for step, v in epochs.items() if v},
            sum(len(v) for v in epochs.values()) // 2,
            "chains",
        )
    log = pl.read_ndjson(root / "logs" / "time_log.jsonl")
    print(log.group_by("phase", "device").agg(hours=pl.col("seconds").sum() / 3600, n=pl.len()))


def print_explanations(*, rows: pl.DataFrame, pv: pl.DataFrame) -> None:
    """Print the checks that explain the slices that went against the prediction."""
    section(title="Checks: bias, leave-one-month-out, evening peak by season, gain by day class")
    national = rows.filter(pl.col("origin") == ORIGIN)
    print(
        national.group_by("system")
        .agg(mean_error_mw=pl.col("error").mean(), median_error_mw=pl.col("error").median())
        .filter(pl.col("system").is_in(list(SYSTEMS)))
        .sort("system")
        .with_columns(pl.col(pl.Float64).round(1))
    )
    k1 = seed_mean_ae(rows=rows, system="k1")
    oracle = seed_mean_ae(rows=rows, system="k1-o")
    joined = k1.join(oracle, on=["time", "month"], suffix="_o").with_columns(
        diff=pl.col("ae_o") - pl.col("ae"),
        local_hour=pl.col("time").dt.hour(),
    )
    monthly = joined.group_by("month").agg(c1=pl.col("diff").mean(), n=pl.len())
    without = monthly.filter(pl.col("month") != "2023-10")
    print(
        f"C1 over the 41 months: {monthly['c1'].mean():.1f}; without 2023-10: "
        f"{without['c1'].mean():.1f} MW; 2023-10 alone: "
        f"{monthly.filter(pl.col('month') == '2023-10')['c1'][0]:.1f} MW"
    )
    wide = (
        national.filter((pl.col("local_hour") == 17) & pl.col("system").is_in(["k1", "k1-o"]))
        .with_columns(
            season=pl.col("local_date")
            .dt.month()
            .is_between(4, 9)
            .replace_strict({True: "Apr-Sep", False: "Oct-Mar"})
        )
        .group_by("system", "season")
        .agg(mae=pl.col("ae").mean(), n=pl.len())
        .pivot(on="system", index=["season", "n"], values="mae")
        .with_columns(change=pl.col("k1-o") - pl.col("k1"))
    )
    print("evening peak (17:00 local) by season:")
    print(wide.with_columns(pl.col(pl.Float64).round(1)))
    day_pv = (
        pv.filter(pl.col("series_id") == "GB")
        .with_columns(day=pl.col("time").dt.date(), month=pl.col("time").dt.strftime("%Y-%m"))
        .group_by("day", "month")
        .agg(energy=pl.col("pv_live_generation_mw").sum())
        .with_columns(rank=pl.col("energy").rank("average").over("month") / pl.len().over("month"))
        .with_columns(
            day_class=pl.when(pl.col("rank") <= 1 / 3)
            .then(pl.lit("dullest third"))
            .when(pl.col("rank") <= 2 / 3)
            .then(pl.lit("middle third"))
            .otherwise(pl.lit("sunniest third"))
        )
    )
    classed = (
        rows.filter((pl.col("origin") == ORIGIN) & pl.col("system").is_in(["k1", "k1-o"]))
        .with_columns(day=pl.col("local_date"))
        .group_by("system", "day", "time", "seed")
        .agg(ae=pl.col("ae").mean())
        .join(day_pv, on="day")
        .group_by("system", "day_class")
        .agg(mae=pl.col("ae").mean(), n=pl.len())
        .pivot(on="system", index=["day_class", "n"], values="mae")
        .with_columns(change=pl.col("k1-o") - pl.col("k1"))
    )
    print("gain by the day's PV_Live energy, ranked within each month:")
    print(classed.with_columns(pl.col(pl.Float64).round(1)))


def pick_weeks(*, pv: pl.DataFrame, rows: pl.DataFrame) -> tuple[date, date]:
    """Return the Mondays of the sunniest and the cloudiest full summer weeks of the scored rows."""
    covered = (
        rows.filter((pl.col("origin") == ORIGIN) & (pl.col("system") == "k1-o"))
        .filter(pl.col("local_date").dt.month().is_in(SUMMER_MONTHS))
        .group_by(monday=pl.col("local_date").dt.truncate("1w"))
        .agg(hours=pl.col("time").n_unique())
        .filter(pl.col("hours") == HOURS_PER_WEEK)
    )
    national = (
        pv.filter(pl.col("series_id") == "GB")
        .with_columns(monday=pl.col("time").dt.truncate("1w").dt.date())
        .group_by("monday")
        .agg(energy=pl.col("pv_live_generation_mw").sum())
        .join(covered, on="monday")
        .sort("energy")
    )
    section(title="Weeks drawn (PV_Live energy, GWh)")
    print(national.head(1).with_columns(pl.col("energy") / 1000))
    print(national.tail(1).with_columns(pl.col("energy") / 1000))
    return national["monday"][-1], national["monday"][0]


def week_chart(
    *, rows: pl.DataFrame, pv: pl.DataFrame, monday: date, label: str, show_legend: bool
) -> alt.VConcatChart:
    """Return one week's demand panel above the same week's PV_Live panel."""
    week = rows.filter(
        (pl.col("origin") == ORIGIN)
        & pl.col("local_date").is_between(monday, monday + timedelta(days=6))
    )
    forecasts = (
        week.filter(pl.col("system").is_in(["k1", "k1-o"]))
        .group_by("system", "time")
        .agg(gw=pl.col("q50").mean() / 1000)
    )
    neso = week.filter(pl.col("system") == "neso").select(
        system=pl.lit("neso"),
        time=pl.col("time"),
        gw=(pl.col("actual_mw") - pl.col("error")) / 1000,
    )
    actual = (
        week.filter((pl.col("system") == "k1") & (pl.col("seed") == 0))
        .select("system", "time", gw=pl.col("actual_mw") / 1000)
        .with_columns(system=pl.lit("actual"))
    )
    names = {"actual": "INDO (measured demand)", **{k: v[0] for k, v in SYSTEMS.items()}}
    colours = {"actual": BLACK_1, **{k: v[1] for k, v in SYSTEMS.items()}}
    chosen = ["actual", "k1", "k1-o", "neso"]
    lines = (
        pl.concat([actual.select(forecasts.columns), forecasts, neso.select(forecasts.columns)])
        .filter(pl.col("system").is_in(chosen))
        .with_columns(name=pl.col("system").replace_strict(names))
    )
    demand = (
        alt.Chart(lines, mark=alt.MarkDef(type="line", strokeWidth=1.5))
        .encode(
            x=alt.X("time:T", title=None, axis=alt.Axis(format="%a %d %b", labels=False)),
            y=alt.Y("gw:Q", title="National demand (GW)", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "name:N",
                scale=alt.Scale(
                    domain=[names[s] for s in chosen], range=[colours[s] for s in chosen]
                ),
                legend=top_legend(symbolType="stroke", symbolStrokeWidth=2)
                if show_legend
                else None,
            ),
        )
        .properties(
            width=PLOT_WIDTH_PX,
            height=PANEL_HEIGHT_PX,
            title=bold_title(text=f"{label}: demand and forecasts"),
        )
    )
    solar = pv.filter(
        (pl.col("series_id") == "GB")
        & pl.col("time").is_between(
            pl.lit(monday).cast(pl.Datetime("us")),
            pl.lit(monday + timedelta(days=7)).cast(pl.Datetime("us")),
            closed="left",
        )
    ).select("time", gw=pl.col("pv_live_generation_mw") / 1000, name=pl.lit("PV_Live generation"))
    solar_chart = (
        alt.Chart(solar, mark=alt.MarkDef(type="line", strokeWidth=1.5))
        .encode(
            x=alt.X("time:T", title="Time (UTC)", axis=alt.Axis(format="%a %d %b")),
            y=alt.Y("gw:Q", title="Solar generation (GW)", scale=alt.Scale(zero=True)),
            color=alt.Color(
                "name:N",
                scale=alt.Scale(domain=["PV_Live generation"], range=[DATA_BLUE]),
                legend=top_legend(symbolType="stroke", symbolStrokeWidth=2)
                if show_legend
                else None,
            ),
        )
        .properties(
            width=PLOT_WIDTH_PX,
            height=PANEL_HEIGHT_PX - 50,
            title=bold_title(text=f"{label}: solar generation, Great Britain"),
        )
    )
    return alt.vconcat(
        demand,
        solar_chart,
        spacing=SPACING_PX,
        resolve=alt.Resolve(scale=alt.ScaleResolveMap(color="independent")),
    )


def weeks_chart(
    *, rows: pl.DataFrame, pv: pl.DataFrame, sunny: date, cloudy: date
) -> alt.VConcatChart:
    """Return the sunny week above the cloudy week."""
    return alt.vconcat(
        week_chart(
            rows=rows,
            pv=pv,
            monday=sunny,
            label=f"Sunny week from {sunny:%-d %B %Y}",
            show_legend=True,
        ),
        week_chart(
            rows=rows,
            pv=pv,
            monday=cloudy,
            label=f"Cloudy week from {cloudy:%-d %B %Y}",
            show_legend=False,
        ),
        spacing=SPACING_PX + 14,
        resolve=alt.Resolve(scale=alt.ScaleResolveMap(color="independent")),
        title=alt.TitleParams(
            text="The oracle's forecast follows the weather of the day",
            subtitle=[
                "Forecasts issued at 09:00 UTC on the day before; K1 and K1-O are the median",
                "forecast averaged over 3 seeds. The sunniest and the cloudiest of the full weeks",
                "from May to August in the scored months.",
            ],
            anchor="start",
            offset=14,
        ),
    )


def hour_chart(*, by_hour: pl.DataFrame) -> alt.Chart:
    """Return each system's MAE by UTC hour."""
    frame = by_hour.filter(pl.col("system").is_in(list(SYSTEMS))).with_columns(
        name=pl.col("system").replace_strict({k: v[0] for k, v in SYSTEMS.items()})
    )
    return (
        alt.Chart(frame, mark=alt.MarkDef(type="line", strokeWidth=1.5, point=True))
        .encode(
            x=alt.X(
                "utc_hour:Q", title="UTC hour of the target day", axis=alt.Axis(values=HOUR_TICKS)
            ),
            y=alt.Y("mae_mw:Q", title="MAE of the median forecast (MW; smaller is better)"),
            color=alt.Color(
                "name:N",
                scale=alt.Scale(
                    domain=[v[0] for v in SYSTEMS.values()], range=[v[1] for v in SYSTEMS.values()]
                ),
                legend=top_legend(symbolType=LINE_WITH_DOT, symbolStrokeWidth=1.5),
            ),
        )
        .properties(
            width=PLOT_WIDTH_PX,
            height=PANEL_HEIGHT_PX + 60,
            title=alt.TitleParams(
                text="The oracle removes error in the daylight hours",
                subtitle=[
                    "GB national demand, 29,925 hours from January 2023 to May 2026, issued at",
                    "09:00 UTC on the day before; the three K1 arms are averaged over 3 seeds.",
                ],
                anchor="start",
                offset=14,
            ),
        )
    )


def contrast_chart(*, final: dict[str, Any]) -> alt.LayerChart | alt.FacetChart:
    """Return each planned contrast's estimate with its bootstrap and t intervals."""
    records = [
        {"name": CONTRASTS[key], **final["contrasts"][key]}
        for key in CONTRASTS
        if key in final["contrasts"]
    ]
    frame = pl.DataFrame(records).select(
        "name", "estimate", "bootstrap_lower", "bootstrap_upper", "t_lower", "t_upper"
    )
    order = list(CONTRASTS.values())
    y = alt.Y("name:N", sort=order, title=None, axis=alt.Axis(labelLimit=0))
    rule_names = ["98.33% bootstrap interval", "No change", "Pre-registered -51 and -20 MW lines"]
    rule_colours = [DATA_PURPLE, BLACK_1, BRAND_ORANGE]
    rule_dashes = [[1, 0], [1, 0], [5, 4]]
    bars = alt.Chart(
        frame.with_columns(kind=pl.lit(rule_names[0])), mark=alt.MarkDef(type="rule", strokeWidth=2)
    ).encode(
        y=y,
        x=alt.X("bootstrap_lower:Q", title="Change in MAE (MW; more negative is better)"),
        x2="bootstrap_upper:Q",
        color=alt.Color(
            "kind:N",
            scale=alt.Scale(domain=rule_names, range=rule_colours),
            legend=top_legend(symbolType="stroke", symbolStrokeWidth=2),
        ),
        strokeDash=alt.StrokeDash(
            "kind:N", scale=alt.Scale(domain=rule_names, range=rule_dashes), legend=None
        ),
    )
    reference = alt.Chart(
        pl.DataFrame(
            {"x": [0.0, -51.0, -20.0], "kind": [rule_names[1], rule_names[2], rule_names[2]]}
        ),
        mark=alt.MarkDef(type="rule", strokeWidth=1.5),
    ).encode(
        x="x:Q",
        color=alt.Color(
            "kind:N", scale=alt.Scale(domain=rule_names, range=rule_colours), legend=None
        ),
        strokeDash=alt.StrokeDash(
            "kind:N", scale=alt.Scale(domain=rule_names, range=rule_dashes), legend=None
        ),
    )
    dots = alt.Chart(
        frame.with_columns(point=pl.lit("Estimate")),
        mark=alt.MarkDef(type="point", filled=True, size=70, color=DATA_PURPLE),
    ).encode(
        y=y,
        x="estimate:Q",
        shape=alt.Shape(
            "point:N",
            scale=alt.Scale(domain=["Estimate"], range=["circle"]),
            legend=alt.Legend(orient="top", labelLimit=0, title=None, symbolFillColor=DATA_PURPLE),
        ),
    )
    return alt.layer(
        bars,
        dots,
        reference,
        resolve=alt.Resolve(
            scale=alt.ScaleResolveMap(
                color="independent", strokeDash="independent", shape="independent"
            )
        ),
        width=PLOT_WIDTH_PX - 90,
        height=170,
        title=alt.TitleParams(
            text="Given the solar generation that happened, K1's error falls by about 90 MW",
            subtitle=[
                "Change in the MAE of the median forecast over 41 monthly folds and 3 seeds,",
                "against K1 (C1, C3), NESO (C2), and K1-L (last row).",
            ],
            anchor="start",
            offset=14,
        ),
    )


def losses_chart(*, root: Path, reference: Path) -> alt.VConcatChart:
    """Return the training and validation loss of K1 and K1-O for one fold and seed."""
    arms = {
        "k1": ("K1", BRAND_ORANGE, reference),
        "k1-o": ("K1-O", DATA_PURPLE, root),
    }
    records = []
    for arm, (name, _, base) in arms.items():
        path = base / "chains" / arm / LOSS_MONTH / "s0" / "losses.json"
        for step, entry in read_json(path=path).items():
            for epoch in entry["log"]:
                for kind, key in ((TRAIN_LABEL, "train_loss"), (VALID_LABEL, "val_nll")):
                    records.append(
                        {
                            "arm": name,
                            "step": step,
                            "epoch": int(epoch["epoch"]),
                            "kind": kind,
                            "loss": float(epoch[key]),
                            "kept": int(epoch["epoch"]) == entry["best_epoch"],
                        }
                    )
    frame = pl.DataFrame(records)
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=[a[0] for a in arms.values()], range=[a[1] for a in arms.values()]),
        legend=top_legend(symbolType="stroke", symbolStrokeWidth=2),
    )
    dash = alt.StrokeDash(
        "kind:N",
        scale=alt.Scale(domain=[TRAIN_LABEL, VALID_LABEL], range=[[1, 0], [5, 3]]),
        legend=alt.Legend(
            orient="top", labelLimit=0, title=None, symbolType="stroke", symbolStrokeColor=BLACK_1
        ),
    )
    panels = []
    for step in ("ens", "finetune"):
        part = frame.filter((pl.col("step") == step) & (pl.col("epoch") >= LOSS_FIRST_EPOCH[step]))
        lines = alt.Chart(part, mark=alt.MarkDef(type="line", strokeWidth=1.5)).encode(
            x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1, format="d")),
            y=alt.Y(
                "loss:Q",
                title="Loss (negative log-likelihood; training includes the penalty)",
                scale=alt.Scale(zero=False),
            ),
            color=colour,
            strokeDash=dash,
            detail="kind:N",
        )
        kept = alt.Chart(
            part.filter(pl.col("kept") & (pl.col("kind") == VALID_LABEL)).with_columns(
                marker=pl.lit("stored epoch")
            ),
            mark=alt.MarkDef(type="point", filled=True, size=50),
        ).encode(
            x="epoch:Q",
            y="loss:Q",
            color=alt.Color(
                "arm:N", scale=alt.Scale(domain=[a[0] for a in arms.values()]), legend=None
            ),
            shape=alt.Shape(
                "marker:N",
                scale=alt.Scale(domain=["stored epoch"], range=["circle"]),
                legend=alt.Legend(orient="top", labelLimit=0, title=None, symbolFillColor=BLACK_1),
            ),
        )
        panels.append(
            alt.layer(lines, kept).properties(
                width=PLOT_WIDTH_PX - 60,
                height=PANEL_HEIGHT_PX,
                title=bold_title(
                    text=f"Step: {STEP_NAMES[step]} (from epoch {LOSS_FIRST_EPOCH[step]})"
                ),
            )
        )
    return alt.vconcat(*panels, spacing=SPACING_PX).properties(
        title=alt.TitleParams(
            text="Training and validation loss (smaller is better)",
            subtitle=[
                f"Test month {LOSS_MONTH}, seed 0. Solid line: training loss, which includes the",
                "penalty. Dashed line: validation loss on experiment 799's held-out weeks.",
                "The dot marks the stored epoch. K1-Ns is not drawn.",
            ],
            anchor="start",
            offset=14,
        )
    )


def main() -> None:
    """Print the numbers and draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "docs" / "ml-experiments" / FOLDER,
    )
    args = parser.parse_args()
    data = Path(os.environ["DATA_PATH_INTERNAL"]) / "ml-experiments"
    root = data / FOLDER
    reference = data / REFERENCE_FOLDER
    scores = root / "scores"
    final = read_json(path=scores / "final.json")
    verdict = read_json(path=scores / "verdict.json")
    screen = read_json(path=scores / "screen.json")
    metrics = pl.read_parquet(scores / "metrics.parquet")
    slices = pl.read_parquet(scores / "slices.parquet")
    by_hour = pl.read_parquet(scores / "by_hour.parquet")
    regional = pl.read_parquet(scores / "regional.parquet")
    rows = pl.read_parquet(scores / "rows.parquet")
    pv = pv_live_hourly()
    print_headline(metrics=metrics)
    print_contrasts(final=final, verdict=verdict)
    print_slices(slices=slices)
    print_by_hour(by_hour=by_hour)
    print_regional(regional=regional)
    print_months_and_seeds(rows=rows)
    print_screen(screen=screen)
    print_training(root=root, reference=reference)
    print_explanations(rows=rows, pv=pv)
    sunny, cloudy = pick_weeks(pv=pv, rows=rows)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    charts: dict[str, alt.TopLevelMixin] = {
        "contrasts.svg": contrast_chart(final=final),
        "error_by_hour.svg": hour_chart(by_hour=by_hour),
        "solar_weeks.svg": weeks_chart(rows=rows, pv=pv, sunny=sunny, cloudy=cloudy),
        "losses.svg": losses_chart(root=root, reference=reference),
    }
    for name, chart in charts.items():
        chart.save(str(args.figures_dir / name))
    print(f"\nWrote {list(charts)} to {args.figures_dir}.")


if __name__ == "__main__":
    main()
