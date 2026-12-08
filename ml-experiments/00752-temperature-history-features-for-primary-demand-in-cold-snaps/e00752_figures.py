# ruff: noqa: E501, PERF401
"""Experiment 752: the figures of the write-up (CPU).

README. Writes SVG files under `<root>/figures/` (run each through `npx svgo@4 --multipass --precision=1
--final-newline` before committing) from the stored forecasts and the score tables of `e00752_score.py`:

- `readings.svg`: the family readings C1, C2, and C3, the placebo, and the no-harm reading at both
  metering groups (dot: estimate; line: interval; zero: same CRPS as the reference).
- `cold_spell_day_ahead.svg` and `cold_spell_day_5.svg`: the median and the 50% and 90% bands of R1,
  TH, and THP at 6 Primaries (3 signed-MW, 3 MVA-only) over the January 2026 cold spell, seed 0 of
  refit 2026-01, from the lead day named in the file.
- `winter_summer_14_day.svg`: one Primary's 14-day forecasts from one 12:00 origin in winter and
  one in summer.
- `loss_curves.svg`: the per-epoch training and validation loss of stage 3 (refit 2026-01, seed 0) with
  the stored epoch marked, and the stage-1 validation loss of every arm, refit and seed.
- `months.svg`: the paired CRPS difference TH minus R1 in each refit month, for cold nights and for all
  rows, at both metering groups (large dot: mean over the month's seeds; small dot: one fit).
- `placebo_correlation.svg`: the correlation between each TH column and its THP placebo column.
- `replicate.svg`: the family readings again for the winter 2024-25 replicate (descriptive).

Colours are brand colours from `plotting.ocf_theme`: R1 Data Blue, TH Brand Orange, THP Data Purple.
The figures show substation demand, never a generator. Usage: `python e00752_figures.py`.
"""

import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import altair as alt
import e00752_arms as arms_table
import e00752_features as f
import e00752_score as score
import numpy as np
import polars as pl

ROOT: Final[Path] = score.ROOT
OUT: Final[Path] = ROOT / "figures"
COLOURS: Final = {"R1": "#306BFF", "TH": "#FF4901", "THP": "#B701FF"}
WIDTH: Final = 700
SPELL: Final = (datetime(2026, 1, 4, tzinfo=UTC), datetime(2026, 1, 21, tzinfo=UTC))
SPELL_MONTH: Final = "2026-01"
COLOUR_SCALE: Final = alt.Scale(domain=list(COLOURS), range=list(COLOURS.values()))
TAUS: Final = ("q05", "q25", "q50", "q75", "q95")


def save(*, chart: alt.TopLevelMixin, name: str) -> None:
    """Write a chart as SVG (needs `vl-convert-python`)."""
    OUT.mkdir(parents=True, exist_ok=True)
    chart.save(OUT / name)
    print("wrote", OUT / name, flush=True)


def readings_figure(*, replicate: bool = False) -> None:
    """Draw the family readings as dots with intervals (the replicate's readings when `replicate`)."""
    table = pl.read_csv(ROOT / "scores" / ("replicate" if replicate else "") / "readings.csv")
    wanted = [
        ("C1", "C1: TH minus R1, cold nights"), ("C2", "C2: TH minus THP, cold nights"),
        ("C3", "C3: TH minus R1, December to February"), ("placebo", "Placebo: THP minus R1, cold nights"),
        ("noharm", "No harm: TH minus R1, all rows"),
    ]  # fmt: skip
    rows = []
    for key, label in wanted:
        for group in score.GROUPS_OF_LABELS:
            r = table.filter(pl.col("reading") == f"{key} {group}").to_dicts()[0]
            rows.append(
                {
                    "label": label,
                    "group": group,
                    **{k: r[k] for k in ("estimate", "lower", "upper", "level")},
                }
            )
    data = pl.DataFrame(rows)
    title = (
        [
            "Winter 2024-25 replicate (descriptive, 95% intervals). Dot: estimate. Line: interval from",
            "resampling refit months, seeds, and 7-day blocks. Zero: same CRPS as the reference. Days 1 to 10,",
            "refits 2024-12 to 2025-03.",
        ]
        if replicate
        else [
            "Dot: estimate. Line: interval from resampling refit months, seeds, and 7-day blocks.",
            "Intervals: 99.17% for C1 to C3, 95% for the placebo and no-harm readings.",
            "Zero: same CRPS as the reference. Days 1 to 10, refits 2025-11 to 2026-06.",
        ]
    )
    base = alt.Chart(data).encode(y=alt.Y("label:N", sort=[w[1] for w in wanted], title=None, axis=alt.Axis(labelLimit=330)), color=alt.Color("group:N", title="Metering group", scale=alt.Scale(range=["#306BFF", "#FF4901"])), yOffset="group:N")  # fmt: skip
    chart = (
        base.mark_rule().encode(x=alt.X("lower:Q", title="CRPS difference (points of capacity; more negative is better)"), x2="upper:Q")  # ty: ignore[missing-attribute]
        + base.mark_point(filled=True, size=70).encode(x="estimate:Q")  # ty: ignore[missing-attribute]
        + alt.Chart(pl.DataFrame({"x": [0.0]})).mark_rule(color="#555").encode(x="x:Q")  # ty: ignore[missing-attribute]
    ).properties(width=WIDTH - 420, height=240, title=title)  # fmt: skip
    save(chart=chart, name="replicate.svg" if replicate else "readings.svg")


def forecast_rows(*, arm: str, month: str, seed: int) -> pl.DataFrame:
    """Return an arm's contract rows (MW) of one fit with the lead in hours."""
    rows = score.contract_from_fit(path=score.fit_path(root=ROOT, arm=arm, month=month, seed=seed))
    return rows.with_columns(
        lead_h=(pl.col("valid_time") - pl.col("power_fcst_init_time")).dt.total_minutes() / 60.0
    )


def actuals(*, ctx: score.Context, label: str) -> pl.DataFrame:
    """Return the cleaned power of one Primary on the grid, in MW."""
    tsid = f.primaries().filter(pl.col("d_label") == label)["time_series_id"].item()
    row = ctx.row_of_tsid[tsid]
    times = score.times_of_grid(n=ctx.grid.shape[1])
    return pl.DataFrame({"valid_time": times, "actual": ctx.grid[row]}).drop_nulls()


def unit(label: str) -> str:
    """Return the unit of a Primary's metered power: MW for the signed-MW group, else MVA."""
    return "MW" if label in f.SIX_SIGNED else "MVA"


def cold_spell_figures(*, ctx: score.Context) -> None:
    """Draw the day-ahead and day-5 forecasts of 6 Primaries over the January 2026 cold spell."""
    labels = [
        f.SIX_SIGNED[0],
        f.SIX_SIGNED[2],
        f.SIX_SIGNED[3],
        f.EIGHT_MVA[0],
        f.EIGHT_MVA[2],
        f.EIGHT_MVA[3],
    ]  # 6 panels keep each SVG under 500 KB
    frames = {a: forecast_rows(arm=a, month=SPELL_MONTH, seed=0) for a in score.ARMS}
    for name, lo, hi in (("day_ahead", 0.0, 24.0), ("day_5", 96.0, 120.0)):
        parts, act = [], []
        for label in labels:
            tsid = f.primaries().filter(pl.col("d_label") == label)["time_series_id"].item()
            for arm, fr in frames.items():
                sel = fr.filter(
                    (pl.col("time_series_id") == tsid)
                    & (pl.col("lead_h") > lo)
                    & (pl.col("lead_h") <= hi)
                    & pl.col("valid_time").is_between(*SPELL)
                )
                parts.append(sel.with_columns(arm=pl.lit(arm), label=pl.lit(label)))
            act.append(
                actuals(ctx=ctx, label=label)
                .filter(pl.col("valid_time").is_between(*SPELL))
                .with_columns(label=pl.lit(label))
            )
        data, truth = (
            pl.concat(parts).with_columns(pl.col(list(TAUS)).round(2)),
            pl.concat(act).with_columns(pl.col("actual").round(2)),
        )
        x = alt.X("valid_time:T", title="Valid time (UTC)")
        col = alt.Color("arm:N", scale=COLOUR_SCALE, title="Arm")
        panels = []
        for label in labels:
            d, t = data.filter(pl.col("label") == label), truth.filter(pl.col("label") == label)
            b90 = (
                alt.Chart(d)  # ty: ignore[missing-attribute]
                .mark_area(opacity=0.12)
                .encode(
                    x=x, y=alt.Y("q05:Q", title=f"{label} ({unit(label)})"), y2="q95:Q", color=col
                )
            )
            b50 = alt.Chart(d).mark_area(opacity=0.25).encode(x=x, y="q25:Q", y2="q75:Q", color=col)  # ty: ignore[missing-attribute]
            med = alt.Chart(d).mark_line(strokeWidth=1.2).encode(x=x, y="q50:Q", color=col)  # ty: ignore[missing-attribute]
            obs = alt.Chart(t).mark_line(color="black", strokeWidth=0.8).encode(x=x, y="actual:Q")  # ty: ignore[missing-attribute]
            panels.append(alt.layer(b90, b50, med, obs).properties(width=WIDTH - 80, height=90))
        chart = alt.vconcat(*panels).resolve_scale(color="shared").properties(  # ty: ignore[missing-attribute]
            title=[f"Forecast from the {name.replace('_', ' ')} lead, refit {SPELL_MONTH}, seed 0, cold spell in January 2026.", "Line: median. Dark band: 50%. Light band: 90%. Black: cleaned actual power."]
        )  # fmt: skip
        save(chart=chart, name=f"cold_spell_{name}.svg")


def long_range_figure(*, ctx: score.Context) -> None:
    """Draw one Primary's 14-day forecasts from a winter and a summer origin."""
    label = f.SIX_SIGNED[0]
    tsid = f.primaries().filter(pl.col("d_label") == label)["time_series_id"].item()
    parts = []
    for season, month, origin in (
        ("winter", "2026-01", datetime(2026, 1, 12, 12, tzinfo=UTC)),
        ("summer", "2026-06", datetime(2026, 6, 10, 12, tzinfo=UTC)),
    ):
        for arm in score.ARMS:
            fr = forecast_rows(arm=arm, month=month, seed=0).filter(
                (pl.col("time_series_id") == tsid) & (pl.col("power_fcst_init_time") == origin)
            )
            parts.append(
                fr.with_columns(arm=pl.lit(arm), season=pl.lit(season), hours=pl.col("lead_h"))
            )
    data = pl.concat(parts)
    truth = []
    for season, origin in (
        ("winter", datetime(2026, 1, 12, 12, tzinfo=UTC)),
        ("summer", datetime(2026, 6, 10, 12, tzinfo=UTC)),
    ):
        a = actuals(ctx=ctx, label=label).filter(
            (pl.col("valid_time") >= origin) & (pl.col("valid_time") <= origin + timedelta(days=14))
        )
        truth.append(
            a.with_columns(
                season=pl.lit(season),
                hours=(pl.col("valid_time") - origin).dt.total_minutes() / 60.0,
                actual=pl.col("actual").round(2),
            )
        )
    truth_all = pl.concat(truth)
    x = alt.X(
        "hours:Q",
        title="Hours after the 12:00 origin",
        axis=alt.Axis(values=[0, 48, 96, 144, 192, 240, 288, 336]),
    )
    col = alt.Color("arm:N", scale=COLOUR_SCALE, title="Arm")
    panels = []
    for season in ("winter", "summer"):
        d, t = data.filter(pl.col("season") == season), truth_all.filter(pl.col("season") == season)
        layers = [
            alt.Chart(d)  # ty: ignore[missing-attribute]
            .mark_area(opacity=0.12)
            .encode(x=x, y=alt.Y("q05:Q", title="Power (MW)"), y2="q95:Q", color=col),
            alt.Chart(d).mark_line(strokeWidth=1.1).encode(x=x, y="q50:Q", color=col),  # ty: ignore[missing-attribute]
            alt.Chart(t).mark_line(color="black", strokeWidth=0.8).encode(x=x, y="actual:Q"),  # ty: ignore[missing-attribute]
        ]
        panels.append(
            alt.layer(*layers).properties(
                width=WIDTH - 80, height=130, title=f"{season.capitalize()} origin"
            )
        )
    chart = alt.vconcat(*panels).resolve_scale(color="shared").properties(title=["14-day forecast of one signed-MW Primary from one 12:00 origin, seed 0.", "Line: median. Band: 90%. Black: cleaned actual power. Winter origin in January 2026, summer origin in June 2026."])  # fmt: skip  # ty: ignore[missing-attribute]
    save(chart=chart, name="winter_summer_14_day.svg")


def loss_figure() -> None:
    """Draw the stage-3 validation loss per epoch and the stage-1 validation loss of every fit."""
    rows, stored = [], []
    for arm in score.ARMS:
        path = ROOT / "arms" / f"k1_{arm}_sp1" / "work" / "history" / "2026-01_d0_s0.json"
        if path.exists():
            payload = json.loads(path.read_text())
            for i, r in enumerate(payload["history"], start=1):
                rows.append({"arm": arm, "epoch": i, "val_nll": r["val_nll"], "kind": "validation"})
                rows.append(
                    {
                        "arm": arm,
                        "epoch": i,
                        "val_nll": r["train_nll_unweighted"],
                        "kind": "training",
                    }
                )
            stored.append(
                {"arm": arm, "epoch": payload["stored_epoch"], "val_nll": payload["val_nll_in_log"]}
            )
    long = pl.DataFrame(rows)
    line = alt.Chart(long).mark_line().encode(x=alt.X("epoch:Q", title="Epoch of stage 3", axis=alt.Axis(values=list(range(1, 10)))), y=alt.Y("val_nll:Q", title="Loss (negative log-likelihood; smaller is better)", scale=alt.Scale(zero=False)), color=alt.Color("arm:N", scale=COLOUR_SCALE, title="Arm"), strokeDash=alt.StrokeDash("kind:N", title="Loss", scale=alt.Scale(domain=["validation", "training"], range=[[1, 0], [4, 3]])))  # ty: ignore[missing-attribute]  # fmt: skip
    marks = alt.Chart(pl.DataFrame(stored)).mark_point(shape="diamond", size=160, filled=True, stroke="black", strokeWidth=1).encode(x="epoch:Q", y="val_nll:Q", color=alt.Color("arm:N", scale=COLOUR_SCALE, title="Arm"))  # ty: ignore[missing-attribute]  # fmt: skip
    curve = (line + marks).properties(width=WIDTH - 80, height=200, title=["Stage 3, refit 2026-01, seed 0. Solid: validation loss. Dashed: training loss.", "Diamond: the epoch whose weights were stored."])  # fmt: skip
    pre = []
    for arm in score.ARMS:
        for path in sorted(
            (ROOT / "arms" / f"k1_{arm}_sp1" / "work" / "history_pre").glob("*.json")
        ):
            payload = json.loads(path.read_text())
            pre.append({"arm": arm, "fit": path.stem, "val_nll": payload["val_nll"]})
    dots = (
        alt.Chart(pl.DataFrame(pre)).mark_point(filled=True, opacity=0.7).encode(x=alt.X("fit:N", title="Refit month and seed"), y=alt.Y("val_nll:Q", title="Stage-1 validation loss (smaller is better)", scale=alt.Scale(zero=False)), color=alt.Color("arm:N", scale=COLOUR_SCALE))  # ty: ignore[missing-attribute]
        .properties(width=WIDTH - 80, height=200, title="Stage 1, every fit")
    )  # fmt: skip
    save(chart=alt.vconcat(curve, dots), name="loss_curves.svg")


def month_figure() -> None:
    """Draw the paired CRPS difference TH minus R1 per refit month, for cold nights and for all rows."""
    ctx = score.make_context()
    arms = {a: score.load_arm(arm=a, months=score.MONTHS) for a in ("R1", "TH")}
    assert all(v is not None for v in arms.values()), "missing cell files"
    pair = score.make_pair(
        a=arms["TH"],  # ty: ignore[invalid-argument-type]
        b=arms["R1"],  # ty: ignore[invalid-argument-type]
        name="TH",
        reference="R1",
        ctx=ctx,
        months=score.MONTHS,  # ty: ignore[invalid-argument-type]
    )
    masks = score.slice_masks(pair=pair, ctx=ctx)
    masks.pop("_primary")
    rows = []
    for group, wanted in score.GROUPS_OF_LABELS.items():
        gm = score.group_mask(pair=pair, labels=ctx.labels, wanted=wanted)
        for slice_name, panel in (("cold nights", "Cold nights"), ("all rows", "All rows")):
            d, n, _ = score.gather(pair=pair, mask=masks[slice_name] & gm, column="d_crps")
            for mi, month in enumerate(score.MONTHS):
                if n[mi].sum() == 0:
                    continue
                n_seed = int(pair.seeds[mi])
                rows.append(
                    {
                        "panel": panel,
                        "group": group,
                        "month": month,
                        "kind": "month",
                        "diff": float(d[mi].sum() / n[mi].sum()),
                        "seeds": n_seed,
                    }
                )
                for s in range(n_seed):
                    if n[mi, s].sum() > 0:
                        rows.append(
                            {
                                "panel": panel,
                                "group": group,
                                "month": month,
                                "kind": "fit",
                                "diff": float(d[mi, s].sum() / n[mi, s].sum()),
                                "seeds": n_seed,
                            }
                        )
    data = pl.DataFrame(rows)
    col = alt.Color(
        "group:N", title="Metering group", scale=alt.Scale(range=["#306BFF", "#FF4901"])
    )
    x = alt.X(
        "diff:Q", title="CRPS difference TH minus R1 (points of capacity; more negative is better)"
    )
    y = alt.Y("month:N", title=None, sort=list(score.MONTHS))
    zero = alt.Chart(pl.DataFrame({"x": [0.0]})).mark_rule(color="#555").encode(x="x:Q")  # ty: ignore[missing-attribute]
    panels = []
    for panel in ("Cold nights", "All rows"):
        sub = data.filter(pl.col("panel") == panel)
        fits = alt.Chart(sub.filter(pl.col("kind") == "fit")).mark_point(filled=True, size=14, opacity=0.4).encode(x=x, y=y, color=col, yOffset="group:N")  # ty: ignore[missing-attribute]  # fmt: skip
        means = alt.Chart(sub.filter(pl.col("kind") == "month")).mark_point(filled=True, size=90, stroke="black", strokeWidth=0.6).encode(x=x, y=y, color=col, yOffset="group:N")  # ty: ignore[missing-attribute]  # fmt: skip
        panels.append((fits + means + zero).properties(width=WIDTH - 120, height=230, title=panel))
    chart = alt.vconcat(*panels).resolve_scale(x="shared").properties(title=["Paired CRPS difference by refit month, days 1 to 10. Large dot: mean over the month's seeds.", "Small dot: one fit. Zero: same CRPS as R1. Refits from 2026-04 have 3 seeds, earlier refits 9."])  # fmt: skip  # ty: ignore[missing-attribute]
    save(chart=chart, name="months.svg")


def correlation_figure() -> None:
    """Draw the correlation between each TH column and its THP placebo column."""
    table = pl.read_csv(ROOT / "scores" / "th_thp_correlation.csv")
    long = table.unpivot(index="column", variable_name="source", value_name="correlation").with_columns(
        source=pl.col("source").replace({"correlation_stage1": "Stage 1 rows", "correlation_ens": "Ensemble rows"})
    )  # fmt: skip
    order = table.sort("correlation_ens", descending=True)["column"].to_list()
    chart = (
        alt.Chart(long)  # ty: ignore[missing-attribute]
        .mark_point(filled=True, size=70)
        .encode(x=alt.X("correlation:Q", title="Correlation of the TH column with the same THP column", scale=alt.Scale(domain=[-0.2, 1.0])), y=alt.Y("column:N", sort=order, title=None), color=alt.Color("source:N", title="Rows", scale=alt.Scale(range=["#306BFF", "#FF4901"])), yOffset="source:N")
        .properties(width=WIDTH - 220, height=330, title=["Each column of the temperature-history inputs (TH) against its placebo (THP),", "whose values come from another day. 1 means the placebo carries the same values."])
    )  # fmt: skip
    save(chart=chart, name="placebo_correlation.svg")


def main() -> None:
    """Draw every figure whose inputs exist."""
    assert os.environ.get("DATA_PATH_INTERNAL"), "set DATA_PATH_INTERNAL"
    ctx = score.make_context()
    for step in (
        readings_figure,
        lambda: readings_figure(replicate=True),
        loss_figure,
        month_figure,
        correlation_figure,
    ):
        try:
            step()
        except (FileNotFoundError, ValueError, IndexError) as error:
            print(getattr(step, "__name__", "step"), "skipped:", error)
    for step in (cold_spell_figures, long_range_figure):
        try:
            step(ctx=ctx)
        except FileNotFoundError as error:
            print(getattr(step, "__name__", "step"), "skipped:", error)
    _ = (np, arms_table)


if __name__ == "__main__":
    main()
