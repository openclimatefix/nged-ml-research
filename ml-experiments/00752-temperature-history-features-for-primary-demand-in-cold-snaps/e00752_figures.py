# ruff: noqa: E501
"""Experiment 752: the figures of the write-up (CPU).

README. Writes SVG files under `<root>/figures/` (run each through `npx svgo@4 --multipass --precision=1
--final-newline` before committing) from the stored forecasts and the score tables of `e00752_score.py`:

- `readings.svg`: the family readings C1, C2, and C3, the placebo, and the no-harm reading at both
  metering groups (dot: estimate; line: interval; zero: same CRPS as the reference).
- `cold_spell_day_ahead.svg` and `cold_spell_day_5.svg`: the median and the 50% and 90% bands of R1,
  TH, and THP at 8 Primaries (4 signed-MW, 4 MVA-only) over the January 2026 cold spell, seed 0 of
  refit 2026-01, from the lead day named in the file.
- `winter_summer_14_day.svg`: one Primary's 14-day forecasts from one 12:00 origin in winter and one in
  summer.
- `loss_curves.svg`: the per-epoch validation loss of stage 3 (refit 2026-01, seed 0) and the stage-1
  validation loss of every arm, refit and seed.

Colours are brand colours from `plotting.ocf_theme`: R1 Data Blue, TH Brand Orange, THP Data Purple.
The figures show substation demand, never a generator. Usage: `python e00752_figures.py`.
"""

import json
import os
from datetime import UTC, datetime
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


def readings_figure() -> None:
    """Draw the family readings as dots with intervals."""
    table = pl.read_csv(ROOT / "scores" / "readings.csv")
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
    base = alt.Chart(data).encode(y=alt.Y("label:N", sort=[w[1] for w in wanted], title=None), color=alt.Color("group:N", title="Metering group", scale=alt.Scale(range=["#306BFF", "#FF4901"])), yOffset="group:N")  # fmt: skip
    chart = (
        base.mark_rule().encode(x=alt.X("lower:Q", title="CRPS difference (points of capacity; more negative is better)"), x2="upper:Q")
        + base.mark_point(filled=True, size=70).encode(x="estimate:Q")
        + alt.Chart(pl.DataFrame({"x": [0.0]})).mark_rule(color="#555").encode(x="x:Q")
    ).properties(width=WIDTH - 260, height=240, title=["Dot: estimate. Line: interval from resampling refit months, seeds, and 7-day blocks.", "Zero: same CRPS as the reference. Days 1 to 10, refits 2025-11 to 2026-06."])  # fmt: skip
    save(chart=chart, name="readings.svg")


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


def cold_spell_figures(*, ctx: score.Context) -> None:
    """Draw the day-ahead and day-5 forecasts of 8 Primaries over the January 2026 cold spell."""
    labels = [*f.SIX_SIGNED[:4], *f.EIGHT_MVA[:4]]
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
        data, truth = pl.concat(parts), pl.concat(act)
        x = alt.X("valid_time:T", title="Valid time (UTC)")
        col = alt.Color("arm:N", scale=COLOUR_SCALE, title="Arm")
        panels = []
        for label in labels:
            d, t = data.filter(pl.col("label") == label), truth.filter(pl.col("label") == label)
            b90 = (
                alt.Chart(d)
                .mark_area(opacity=0.12)
                .encode(x=x, y=alt.Y("q05:Q", title=f"{label} (MW)"), y2="q95:Q", color=col)
            )
            b50 = alt.Chart(d).mark_area(opacity=0.25).encode(x=x, y="q25:Q", y2="q75:Q", color=col)
            med = alt.Chart(d).mark_line(strokeWidth=1.2).encode(x=x, y="q50:Q", color=col)
            obs = alt.Chart(t).mark_line(color="black", strokeWidth=0.8).encode(x=x, y="actual:Q")
            panels.append(alt.layer(b90, b50, med, obs).properties(width=WIDTH - 80, height=90))
        chart = alt.vconcat(*panels).resolve_scale(color="shared").properties(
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
    x = alt.X(
        "hours:Q",
        title="Hours after the 12:00 origin",
        axis=alt.Axis(values=[0, 48, 96, 144, 192, 240, 288, 336]),
    )
    col = alt.Color("arm:N", scale=COLOUR_SCALE, title="Arm")
    layers = [
        alt.Chart(data)
        .mark_area(opacity=0.12)
        .encode(x=x, y=alt.Y("q05:Q", title="Power (MW)"), y2="q95:Q", color=col),
        alt.Chart(data).mark_line(strokeWidth=1.1).encode(x=x, y="q50:Q", color=col),
    ]
    chart = alt.layer(*layers).properties(width=WIDTH - 80, height=130).facet(row=alt.Row("season:N", title=None)).resolve_scale(y="independent").properties(title=["14-day forecast of one signed-MW Primary from one 12:00 origin, seed 0.", "Line: median. Band: 90%. Winter origin in January 2026, summer origin in June 2026."])  # fmt: skip
    save(chart=chart, name="winter_summer_14_day.svg")


def loss_figure() -> None:
    """Draw the stage-3 validation loss per epoch and the stage-1 validation loss of every fit."""
    rows = []
    for arm in score.ARMS:
        path = ROOT / "arms" / f"k1_{arm}_sp1" / "work" / "history" / "2026-01_d0_s0.json"
        if path.exists():
            for i, r in enumerate(json.loads(path.read_text())["history"], start=1):
                rows.append({"arm": arm, "epoch": i, **r})
    curve = (
        alt.Chart(pl.DataFrame(rows)).mark_line().encode(x=alt.X("epoch:Q", title="Epoch of stage 3"), y=alt.Y("val_nll:Q", title="Validation loss (negative log-likelihood; smaller is better)", scale=alt.Scale(zero=False)), color=alt.Color("arm:N", scale=COLOUR_SCALE))
        .properties(width=WIDTH - 80, height=200, title="Stage 3, refit 2026-01, seed 0")
    )  # fmt: skip
    pre = []
    for arm in score.ARMS:
        for path in sorted(
            (ROOT / "arms" / f"k1_{arm}_sp1" / "work" / "history_pre").glob("*.json")
        ):
            payload = json.loads(path.read_text())
            pre.append({"arm": arm, "fit": path.stem, "val_nll": payload["val_nll"]})
    dots = (
        alt.Chart(pl.DataFrame(pre)).mark_point(filled=True, opacity=0.7).encode(x=alt.X("fit:N", title="Refit month and seed"), y=alt.Y("val_nll:Q", title="Stage-1 validation loss (smaller is better)", scale=alt.Scale(zero=False)), color=alt.Color("arm:N", scale=COLOUR_SCALE))
        .properties(width=WIDTH - 80, height=200, title="Stage 1, every fit")
    )  # fmt: skip
    save(chart=alt.vconcat(curve, dots), name="loss_curves.svg")


def main() -> None:
    """Draw every figure whose inputs exist."""
    assert os.environ.get("DATA_PATH_INTERNAL"), "set DATA_PATH_INTERNAL"
    ctx = score.make_context()
    for step in (readings_figure, loss_figure):
        try:
            step()
        except (FileNotFoundError, ValueError, IndexError) as error:
            print(step.__name__, "skipped:", error)
    for step in (cold_spell_figures, long_range_figure):
        try:
            step(ctx=ctx)
        except FileNotFoundError as error:
            print(step.__name__, "skipped:", error)
    _ = (np, arms_table)


if __name__ == "__main__":
    main()
