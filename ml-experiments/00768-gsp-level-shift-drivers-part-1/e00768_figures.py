"""Experiment 768: draw the step charts, the validation chart, and the census chart.

Run after `e00768_steps.py` and `e00768_census.py`, with `DATA_PATH_INTERNAL` set and
`ml-experiments/00758-...` on `PYTHONPATH`. Writes SVG files to the folder named by the first
argument (default `figures`). The GSPs are public, so each chart names them.
"""

import sys
from datetime import date
from pathlib import Path
from typing import Final

import altair as alt
import e00768_core as core
import e00768_steps as st
import numpy as np
import polars as pl
from plotting.ocf_theme import BRAND_ORANGE, DATA_BLUE, DATA_GREEN

OUT: Final = st.OUT
FIG: Final = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("figures")
HALF_SPAN: Final = 56
WIDTH: Final = 600
ROW_HEIGHT: Final = 85
GREY: Final = "#555555"


def level_frame(*, mat: dict[str, np.ndarray], col: int, days: list[date], d: int) -> pl.DataFrame:
    """Return the day, night, and midday levels of one series around day index `d`."""
    rows = []
    names = {
        "day": "whole day",
        "night": "night (00:00 to 05:00 UTC)",
        "midday": "midday (10:00 to 15:00 UTC)",
    }
    for kind, label in names.items():
        v = mat[kind][:, col]
        rows += [
            {"day": days[i], "level": float(v[i]), "series": label}
            for i in range(max(0, d - HALF_SPAN), min(len(days), d + HALF_SPAN))
            if np.isfinite(v[i])
        ]
    return pl.DataFrame(rows, schema={"day": pl.Date, "level": pl.Float64, "series": pl.String})


def panel(*, frame: pl.DataFrame, title: str, day: date, legend: bool) -> alt.Chart:
    """Draw one panel of daily levels with a dashed line at the step day."""
    base = alt.Chart(frame).encode(
        x=alt.X("day:T", axis=alt.Axis(format="%d %b %Y", title=None, labelOverlap=True)),
        y=alt.Y("level:Q", title="MW", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "series:N",
            scale=alt.Scale(
                domain=["whole day", "night (00:00 to 05:00 UTC)", "midday (10:00 to 15:00 UTC)"],
                range=[DATA_BLUE, BRAND_ORANGE, DATA_GREEN],
            ),
            legend=alt.Legend(orient="top", title=None) if legend else None,
        ),
    )
    rule = (
        alt.Chart(pl.DataFrame({"day": [day]}))
        .mark_rule(color=GREY, strokeDash=[4, 3])
        .encode(x="day:T")  # ty: ignore[unresolved-attribute]
    )
    return (base.mark_line(size=1.5) + rule).properties(
        width=WIDTH, height=ROW_HEIGHT, title=alt.TitleParams(title, anchor="start", fontSize=11)
    )


def best_opposite(
    *, s_all: dict[str, np.ndarray], thr: dict[str, float], names: list[str], k: int, sign: float
) -> str:
    """Return the candidate whose opposite step within 3 days is largest over its threshold."""
    best, score = "", -1.0
    for n in names:
        v, _ = core.windowed_peak(s=s_all[n], day=k, sign=-sign, radius=st.RADIUS)
        if np.isfinite(v) and v / thr[n] > score:
            best, score = n, v / thr[n]
    return best


def main() -> None:
    """Draw the charts."""
    FIG.mkdir(parents=True, exist_ok=True)
    z = np.load(OUT / "daily_levels.npz")
    names = list(z["names"])
    days = [date.fromisoformat(x) for x in z["days"]]
    mat = {k: z[k] for k in ("day", "night", "midday")}
    col = {n: i for i, n in enumerate(names)}
    thr_tab = pl.read_csv(OUT / "thresholds.csv")
    thr = dict(zip(thr_tab["series"], thr_tab["threshold"], strict=True))
    group = dict(zip(thr_tab["series"], thr_tab["group"], strict=True))
    s_all = {
        n: core.step_statistic(level=mat["day"][:, col[n]], window=st.WINDOW, min_days=20)
        for n in thr
    }
    primary = [n for n in thr if group[n] in st.PRIMARY_GROUPS]
    steps = pl.read_csv(OUT / "steps_primary.csv", try_parse_dates=True)
    for i, r in enumerate(steps.iter_rows(named=True), start=1):
        if not r["day_public"]:
            continue
        name = r["series"]
        day = date.fromisoformat(str(r["day_public"]))
        k = days.index(day)
        sign = 1.0 if r["size_public"] > 0 else -1.0
        cands = [c for c in primary if c != name and not (name == "WALPOLE" and c in st.WALPOLE)]
        other = best_opposite(s_all=s_all, thr=thr, names=cands, k=k, sign=sign)
        mirror = r["best_primary"] or other
        kind = (
            "mirror found"
            if r["best_primary"]
            else "no mirror: the neighbour with the largest opposite move"
        )
        ps = [
            panel(
                frame=level_frame(mat=mat, col=col[name], days=days, d=k),
                title=f"{name} (stepping GSP)",
                day=day,
                legend=True,
            ),
            panel(
                frame=level_frame(mat=mat, col=col[mirror], days=days, d=k),
                title=f"{mirror} ({kind})",
                day=day,
                legend=False,
            ),
        ]
        if name == "WALPOLE":
            ps.extend(
                panel(
                    frame=level_frame(mat=mat, col=col[c], days=days, d=k),
                    title=f"{c} (one of the two Elexon ids of Walpole)",
                    day=day,
                    legend=False,
                )
                for c in st.WALPOLE
            )
        chart = alt.vconcat(*ps).properties(  # ty: ignore[invalid-return-type]
            title=alt.TitleParams(
                [
                    f"{name}: step of {r['size_public']:+.0f} MW on {day} (dashed line)",
                    "Daily mean of Elexon's settled GSP volume over 112 days; positive is import.",
                ],
                anchor="start",
                fontSize=12,
            )
        )
        chart.save(str(FIG / f"step_{i:02d}.svg"))

    # Census chart: share of persistent large steps with a mirror, real against random dates.
    cen = pl.read_csv(OUT / "census_summary.csv")
    n_cen = int(cen["n_steps"][0])
    real = float(cen["n_mirrored"][0]) / n_cen
    null = float(cen["null_rate"][0])
    sp = steps.filter((~pl.col("reverted_758")) & (pl.col("day_758") != date(2026, 10, 24)))
    ours = float(np.mean(sp["mirror_primary"].to_list()))
    ours_null = float(np.mean(sp["null_rate_primary"].to_list()))
    bars = pl.DataFrame(
        {
            "group": [f"Walpole and Bicker Fen ({sp.height} steps)"] * 2
            + [f"Other GSPs of the two groups ({n_cen} steps)"] * 2,
            "kind": ["real steps", "random dates", "real steps", "random dates"],
            "share": [100 * ours, 100 * ours_null, 100 * real, 100 * null],
        }
    )
    c = (
        alt.Chart(bars)
        .mark_bar()
        .encode(  # ty: ignore[unresolved-attribute]
            y=alt.Y("group:N", title=None, axis=alt.Axis(labelLimit=420)),
            x=alt.X("share:Q", title="Steps with a mirror at another GSP (% of steps)"),
            yOffset="kind:N",
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(
                    domain=["real steps", "random dates"], range=[BRAND_ORANGE, DATA_BLUE]
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
        )
        .properties(
            width=WIDTH - 200,
            height=130,
            title=alt.TitleParams(
                ["A mirror is an opposite step of 50% to 150% of the size within 3 days."],
                anchor="start",
                fontSize=12,
            ),
        )
    )
    c.save(str(FIG / "mirror_share.svg"))


if __name__ == "__main__":
    main()
