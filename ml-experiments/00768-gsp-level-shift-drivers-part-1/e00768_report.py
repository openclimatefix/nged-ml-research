"""Experiment 768: classify each primary step and print the numbers the page quotes.

Run after `e00768_steps.py` and `e00768_census.py`. Prints and writes `report.txt`, writes
`classes.csv`, and draws the regime charts. Rules, stated before the run (post hoc, after the
step charts were seen): a step is a "variance change" when the standard deviation of the daily
means in the 28 days after the step day is at least 2 times, or at most half of, that in the 28
days before; the two Walpole ids "move together" when both change in the step's direction by at
least 25% of the step.
"""

import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

import altair as alt
import e00768_core as core
import e00768_steps as st
import numpy as np
import polars as pl
from plotting.ocf_theme import BRAND_ORANGE, DATA_BLUE

OUT: Final = st.OUT
FIG: Final = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("figures")
VARIANCE_RATIO: Final = 2.0
SHAPE_TOLERANCE: Final = 0.3
RUN_CHANGE_SHARE: Final = 0.2
TEMPORARY_PERSISTENCE: Final = 0.5


def main() -> None:  # noqa: PLR0915
    """Print the classes, the component split, and the run-type flag, and draw the regimes."""
    z = np.load(OUT / "daily_levels.npz")
    names = list(z["names"])
    days = [date.fromisoformat(x) for x in z["days"]]
    col = {n: i for i, n in enumerate(names)}
    lvl = z["day"]
    steps = pl.read_csv(OUT / "steps_primary.csv", try_parse_dates=True)
    pub = pl.read_parquet(OUT / "gsp_power.parquet").select("gsp", "time", "rank")
    rows = []
    for r in steps.iter_rows(named=True):
        if not r["day_public"]:
            continue
        k = days.index(date.fromisoformat(str(r["day_public"])))
        x = lvl[:, col[r["series"]]]
        before, after = x[k - 28 : k], x[k : k + 28]
        sd_b, sd_a = float(np.nanstd(before)), float(np.nanstd(after))
        ratio = sd_a / sd_b if sd_b > 0 else float("nan")
        size = r["size_public"]
        night, mid = r["night"], r["midday"]
        shaped = abs(mid - night) > SHAPE_TOLERANCE * max(abs(mid), abs(night))
        if r["mirror_primary"]:
            cls = "mirrored"
        elif r["persistence"] < TEMPORARY_PERSISTENCE:
            cls = "temporary"
        elif shaped:
            cls = "daytime-shaped"
        else:
            cls = "unexplained"
        comp = {}
        if r["series"] == "WALPOLE":
            for c in st.WALPOLE:
                s = core.step_statistic(level=lvl[:, col[c]], window=st.WINDOW, min_days=20)
                comp[c] = float(s[k])
        # Run-type change: share of the half-hours in the 28 days after the step whose run rank is
        # not the commonest rank of the 28 days before, over every id that makes up the series.
        t0 = datetime(days[k].year, days[k].month, days[k].day, tzinfo=UTC)
        members = list(st.WALPOLE) if r["series"] == "WALPOLE" else [r["series"]]
        seg = pub.filter(pl.col("gsp").is_in(members)).filter(
            (pl.col("time") >= t0 - timedelta(days=28)) & (pl.col("time") < t0 + timedelta(days=28))
        )
        b = seg.filter(pl.col("time") < t0)["rank"]
        a = seg.filter(pl.col("time") >= t0)["rank"]
        diff = float((a != b.mode()[0]).mean()) if b.len() and a.len() else float("nan")
        rows.append(
            {
                "series": r["series"],
                "day": str(r["day_public"]),
                "size": size,
                "persistent": r["persistence"] >= TEMPORARY_PERSISTENCE,
                "class": cls,
                "sd_before": sd_b,
                "sd_after": sd_a,
                "sd_ratio": ratio,
                "variance_change": bool(
                    np.isfinite(ratio) and (ratio >= VARIANCE_RATIO or ratio <= 1 / VARIANCE_RATIO)
                ),
                "night": night,
                "midday": mid,
                **{f"S_{k2}": v for k2, v in comp.items()},
                "run_rank_changes": diff,
                "found_public": r["found_public"],
            }
        )
    t = pl.DataFrame(rows, infer_schema_length=None)
    t.write_csv(OUT / "classes.csv")
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(20)
    pl.Config.set_tbl_width_chars(220)
    lines = [str(t)]
    found = t.filter(pl.col("persistent") & pl.col("found_public"))
    n_found_mirrored = int((found["class"] == "mirrored").sum())
    persistent = t.filter(pl.col("persistent"))
    n_run_change = int((persistent["run_rank_changes"] > RUN_CHANGE_SHARE).sum())
    lines.append(f"persistent steps (2026-10-22 left out): {persistent.height}")
    lines.append(str(persistent.group_by("class").len().sort("class")))
    lines.append(f"variance change: {persistent['variance_change'].sum()} of {persistent.height}")
    lines.append(f"steps whose run mix changes by over {RUN_CHANGE_SHARE:.0%}: {n_run_change}")
    lines.append(f"max share {persistent['run_rank_changes'].max():.2f}")
    lines.append(
        f"found in the public series: {found.height}; mirrored among them: {n_found_mirrored}"
    )
    lines.append(str(t.group_by("class").len().sort("class")))
    text = "\n".join(lines)
    print(text)
    (OUT / "report.txt").write_text(text + "\n")

    # Regime charts: 28-day rolling mean and standard deviation of the daily mean, whole record.
    FIG.mkdir(parents=True, exist_ok=True)
    for name, title in (("WALPOLE", "Walpole"), ("BICF_1", "Bicker Fen")):
        x = lvl[:, col[name]]
        out = []
        for i in range(27, len(x)):
            w = x[i - 27 : i + 1]
            if np.isfinite(w).sum() >= 20:
                out.append(
                    {"day": days[i], "mean": float(np.nanmean(w)), "sd": float(np.nanstd(w))}
                )
        f = pl.DataFrame(out)
        marks = pl.DataFrame(
            {
                "day": [
                    date.fromisoformat(d)
                    for d in steps.filter(pl.col("series") == name)["day_public"]
                    .cast(pl.String)
                    .to_list()
                    if d
                ]
            }
        )
        rule = alt.Chart(marks).mark_rule(color="#555555", strokeDash=[4, 3]).encode(x="day:T")  # ty: ignore[unresolved-attribute]
        panels = []
        for field, label, colour in (
            ("mean", "28-day mean (MW)", DATA_BLUE),
            ("sd", "28-day standard deviation (MW)", BRAND_ORANGE),
        ):
            line = (
                alt.Chart(f)  # ty: ignore[unresolved-attribute]
                .mark_line(size=1.5, color=colour)
                .encode(x=alt.X("day:T", title=None), y=alt.Y(f"{field}:Q", title=label))
            )  # ty: ignore[unresolved-attribute]
            panels.append((line + rule).properties(width=600, height=110))
        alt.vconcat(*panels).properties(  # ty: ignore[invalid-return-type]
            title=alt.TitleParams(
                [
                    f"{title}: mean and spread of the daily mean power over the record.",
                    "Dashed lines: the steps experiment 758 found. Positive is import.",
                ],
                anchor="start",
                fontSize=12,
            )
        ).save(str(FIG / f"regimes_{name.lower()}.svg"))
    _ = timedelta


if __name__ == "__main__":
    main()
