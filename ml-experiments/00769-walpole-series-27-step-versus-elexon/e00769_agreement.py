"""Experiment 769: show how closely NGED's series 27 and 28 match Elexon's flows when they agree.

Writes three figures under the experiment's docs folder: `figures/agree_weeks.svg` (three weeks of
half-hours for each GSP), `figures/agree_scatter.svg` (NGED against Elexon and the distribution of
their difference over the agreeing half-hours), and `figures/difference_history.svg` (the daily
difference over the whole history). Writes `agreement.txt`, which holds every number the page
quotes about the agreement, under the experiment's data folder. Run with `DATA_PATH_INTERNAL` set
and this folder on `PYTHONPATH`, then run every SVG through `npx svgo@4 --multipass --precision=1
--final-newline`.
"""

from datetime import date, timedelta
from typing import Final

import altair as alt
import e00769_data as data
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl
from e00769_figures import DOCS, OUT, RULE_GREY, SPLIT_DAY, STEP_DAY, time_x, title, utc
from studies.charts import CONTENT_WIDTH_PX

WALPOLE: Final = data.WALPOLE_SERIES_ID
BICKER_FEN: Final = data.BICKER_FEN_SERIES_ID
AGREEMENT_STARTS: Final = date(2021, 12, 1)
"""The first day from which series 27 matches the Elexon sum to a few MW."""
WALPOLE_AGREES: Final = (AGREEMENT_STARTS, SPLIT_DAY - timedelta(days=1))
WALPOLE_EPISODES: Final = (
    (date(2022, 10, 4), date(2022, 11, 1)),
    (date(2025, 12, 2), date(2026, 1, 25)),
)
"""Spells inside `WALPOLE_AGREES` when the daily largest absolute difference exceeds 15 MW."""
OUTLIER_MW: Final = 15.0
WEEKS: Final = (
    ("winter week", date(2025, 2, 3)),
    ("summer week", date(2025, 6, 2)),
)
"""The Monday of each chosen week; `main` adds the week holding Walpole's largest flow."""
DIFF_TICKS: Final = [-300, -30, -3, 3, 30, 300]
WIDTH_PX: Final = CONTENT_WIDTH_PX - 70
LEGEND: Final = alt.Legend(title=None, orient="top", symbolStrokeWidth=3)


def day_of(column: str) -> pl.Expr:
    """Return the UTC day of each half-hour's start, from its period-end stamp in `column`."""
    return (pl.col(column) - pl.duration(minutes=30)).dt.date()


def agreeing(*, frame: pl.DataFrame, series_id: int) -> pl.DataFrame:
    """Return the half-hours of the agreeing period: all of series 28, and series 27's spells."""
    if series_id == BICKER_FEN:
        return frame
    day = day_of("time")
    keep = day.is_between(*WALPOLE_AGREES)
    for start, end in WALPOLE_EPISODES:
        keep = keep & ~day.is_between(start, end)
    return frame.filter(keep)


def summary(*, frame: pl.DataFrame, label: str) -> str:
    """Return one report line: correlation, slope, and the spread of `nged` minus `elexon`."""
    d = frame["diff"]
    slope = float(np.polyfit(frame["elexon"].to_numpy(), frame["nged"].to_numpy(), 1)[0])
    q = {p: d.quantile(p, interpolation="linear") for p in (0.025, 0.05, 0.5, 0.95, 0.975)}
    return (
        f"{label}: {frame.height} half-hours, {frame['time'].min()} to {frame['time'].max()}; "
        f"correlation {frame.select(pl.corr('nged', 'elexon')).item():.4f}, slope of NGED on "
        f"Elexon {slope:.3f}; NGED minus Elexon mean {d.mean():.2f}, median {q[0.5]:.2f}, "
        f"standard deviation {d.std():.2f}, 2.5% {q[0.025]:.2f}, 97.5% {q[0.975]:.2f}, "
        f"5% {q[0.05]:.2f}, 95% {q[0.95]:.2f} MW; share beyond {OUTLIER_MW:.0f} MW "
        f"{(d.abs() > OUTLIER_MW).mean():.4%}; mean Elexon flow {frame['elexon'].mean():.1f}, "
        f"mean absolute Elexon flow {frame['elexon'].abs().mean():.1f} MW"
    )


def weeks_figure(
    *, pairs: dict[int, pl.DataFrame], weeks: list[tuple[str, date]]
) -> alt.VConcatChart:
    """Draw each week's half-hours of NGED and Elexon, one panel per GSP and week."""
    panels = []
    for label, monday in weeks:
        for sid, frame in pairs.items():
            w = frame.filter(
                pl.col("time").is_between(
                    utc(monday), utc(monday + timedelta(days=7)), closed="right"
                )
            )
            long = w.unpivot(on=["nged", "elexon"], index="time", value_name="mw").with_columns(
                source=pl.col("variable").replace_strict(
                    {"nged": "NGED series", "elexon": "Elexon settled flow"}
                )
            )
            color = alt.Color(
                "source:N",
                scale=alt.Scale(
                    domain=["NGED series", "Elexon settled flow"],
                    range=[ocf.BRAND_ORANGE, ocf.DATA_BLUE],
                ),
                legend=LEGEND,
            )
            x = time_x(field="time:T", title=None, domain=(monday, monday + timedelta(days=7)))
            y = alt.Y("mw:Q", title="MW")
            sunday = monday + timedelta(days=6)
            head = (
                f"{data.GSP_NAMES[sid]}, {label}, {monday:%-d %b} to {sunday:%-d %b %Y}: "
                f"mean difference {w['diff'].mean():.1f} MW"
            )
            chart = alt.layer(
                alt.Chart(long.filter(pl.col("variable") == "nged"))
                .mark_line(strokeWidth=4, aria=False)
                .encode(x=x, y=y, color=color),  # ty: ignore[unresolved-attribute]
                alt.Chart(long.filter(pl.col("variable") == "elexon"))
                .mark_line(strokeWidth=1.2, aria=False)
                .encode(x=x, y=y, color=color),  # ty: ignore[unresolved-attribute]
            ).properties(
                width=WIDTH_PX,
                height=95,
                title=alt.Title(head, anchor="start", fontSize=11, fontWeight="normal"),
            )
            panels.append(chart)
    return alt.vconcat(*panels, spacing=14).properties(
        title=title(
            "When the two sources agree, NGED's half-hourly series (thick orange) lies under "
            "Elexon's settled flow (thin blue), a few MW apart. Walpole: NGED series 27 against "
            "Elexon WALP_1 + WALP_B. Bicker Fen: NGED series 28 against Elexon BICF_1. Half-hours "
            "are drawn at their end, in UTC. Import is positive."
        )
    )


def scatter_figure(*, agree: dict[int, pl.DataFrame]) -> alt.HConcatChart:
    """Draw a binned scatter of NGED against Elexon and a histogram of the difference per GSP."""
    columns = []
    side = (WIDTH_PX - 40) // 2
    for sid, frame in agree.items():
        name = data.GSP_NAMES[sid]
        step = 5.0
        cells = (
            frame.select(
                x=(pl.col("elexon") / step).floor() * step, y=(pl.col("nged") / step).floor() * step
            )
            .group_by("x", "y")
            .len()
            .with_columns(x2=pl.col("x") + step, y2=pl.col("y") + step)
        )
        lo = float(cells.select(pl.min_horizontal(pl.col("x").min(), pl.col("y").min())).item())
        hi = float(cells.select(pl.max_horizontal(pl.col("x2").max(), pl.col("y2").max())).item())
        axis_scale = alt.Scale(domain=[lo, hi], nice=False)
        heat = (
            alt.Chart(cells)
            .mark_rect(aria=False)
            .encode(  # ty: ignore[unresolved-attribute]
                x=alt.X(
                    "x:Q", title=f"Elexon {' + '.join(data.ELEXON_IDS[sid])} (MW)", scale=axis_scale
                ),
                x2="x2:Q",
                y=alt.Y("y:Q", title=f"NGED series {sid} (MW)", scale=axis_scale),
                y2="y2:Q",
                color=alt.Color(
                    "len:Q",
                    title="Half-hours per 5 MW cell",
                    scale=alt.Scale(type="log", range=["#DCE6FF", ocf.DATA_BLUE]),
                    legend=alt.Legend(orient="top", gradientLength=side - 120, titleFontSize=10),
                ),
            )
        )
        diagonal = (
            alt.Chart(pl.DataFrame({"x": [lo, hi], "y": [lo, hi]}))
            .mark_line(color=ocf.BRAND_ORANGE, strokeDash=[4, 3], strokeWidth=1.2)
            .encode(x="x:Q", y="y:Q")  # ty: ignore[unresolved-attribute]
        )
        top = (heat + diagonal).properties(
            width=side,
            height=side,
            title=alt.Title(
                [
                    f"{name}: {frame.height:,} half-hours,",
                    f"correlation {frame.select(pl.corr('nged', 'elexon')).item():.4f}",
                ],
                anchor="start",
                fontSize=11,
                fontWeight="normal",
            ),
        )
        width = 0.25
        hist = (
            frame.select(
                b=(pl.col("diff").clip(-OUTLIER_MW, OUTLIER_MW - width) / width).floor() * width
            )
            .group_by("b")
            .len()
            .with_columns(b2=pl.col("b") + width, share=pl.col("len") / frame.height * 100)
        )
        q_lo, q_hi = (frame["diff"].quantile(p, interpolation="linear") for p in (0.025, 0.975))
        bars = (
            alt.Chart(hist)
            .mark_rect(color=ocf.DATA_BLUE, aria=False)
            .encode(  # ty: ignore[unresolved-attribute]
                x=alt.X(
                    "b:Q",
                    title=f"NGED minus Elexon (MW; clipped at ±{OUTLIER_MW:.0f})",
                    scale=alt.Scale(domain=[-OUTLIER_MW, OUTLIER_MW], nice=False),
                ),
                x2="b2:Q",
                y=alt.Y("share:Q", title="Share of half-hours (%)"),
            )
        )
        band = (
            alt.Chart(pl.DataFrame({"x": [q_lo, q_hi]}))
            .mark_rule(color=RULE_GREY, strokeDash=[3, 2])
            .encode(x="x:Q")  # ty: ignore[unresolved-attribute]
        )
        zero = (
            alt.Chart(pl.DataFrame({"x": [0.0]}))
            .mark_rule(color=ocf.BLACK_1, strokeWidth=0.8)
            .encode(x="x:Q")  # ty: ignore[unresolved-attribute]
        )
        bottom = (bars + band + zero).properties(
            width=side,
            height=120,
            title=alt.Title(
                [
                    f"Mean {frame['diff'].mean():.1f} MW; 95% of half-hours",
                    f"within {q_lo:.1f} to {q_hi:.1f} MW (dashed); black: zero",
                ],
                anchor="start",
                fontSize=11,
                fontWeight="normal",
            ),
        )
        columns.append(alt.vconcat(top, bottom).resolve_scale(color="independent"))
    return (
        alt.hconcat(*columns, spacing=30)
        .resolve_scale(color="independent")
        .properties(
            title=title(
                "Over the agreeing half-hours, NGED's series and Elexon's settled flow sit on the "
                "1:1 line (orange, dashed) at both GSPs. Walpole: 1 Dec 2021 to 15 Aug 2026 less "
                "two spells of disagreement; Bicker Fen: the whole history from Dec 2019. Import "
                "is positive."
            )
        )
    )


def history_figure(*, pairs: dict[int, pl.DataFrame]) -> alt.VConcatChart:
    """Draw each day's mean and 5-95% range of NGED minus Elexon over the whole history."""
    panels = []
    domain = (date(2019, 12, 1), date(2026, 12, 8))
    for sid, frame in pairs.items():
        daily = (
            frame.group_by(day=day_of("time"))
            .agg(
                mean=pl.col("diff").mean(),
                q05=pl.col("diff").quantile(0.05, interpolation="linear"),
                q95=pl.col("diff").quantile(0.95, interpolation="linear"),
                n=pl.len(),
            )
            .filter(pl.col("n") >= 40)
            .sort("day")
            .with_columns(
                t=pl.col("day").cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
                + pl.duration(hours=12)
            )
            .drop("day")
        )
        t_scale = alt.Scale(type="utc", domain=[utc(d).isoformat() for d in domain])
        x = alt.X("t:T", title=None, scale=t_scale, axis=alt.Axis(format="%Y", tickCount="year"))
        y_scale = alt.Scale(type="symlog", constant=1, domain=[-450, 450], nice=False)
        y_axis = alt.Axis(values=DIFF_TICKS, grid=True, labelOverlap=False)
        layers: list[alt.Chart | alt.LayerChart] = []
        if sid == WALPOLE:
            spells = [
                (date(2019, 12, 1), AGREEMENT_STARTS),
                *WALPOLE_EPISODES,
                (SPLIT_DAY, domain[1]),
            ]
            layers.append(
                alt.Chart(
                    pl.DataFrame(
                        {"a": [utc(a) for a, _ in spells], "b": [utc(b) for _, b in spells]}
                    )
                )
                .mark_rect(color=ocf.GREY_2, opacity=0.8)
                .encode(x=alt.X("a:T", scale=t_scale), x2="b:T")  # ty: ignore[unresolved-attribute]
            )
        layers += [
            alt.Chart(daily)
            .mark_area(color=ocf.DATA_BLUE_LIGHT, opacity=0.7, aria=False, clip=True)
            .encode(  # ty: ignore[unresolved-attribute]
                x=x,
                y=alt.Y("q05:Q", scale=y_scale, axis=y_axis, title="NGED minus Elexon (MW)"),
                y2="q95:Q",
            ),
            alt.Chart(daily)
            .mark_line(color=ocf.DATA_BLUE, strokeWidth=0.8, aria=False, clip=True)
            .encode(x=x, y=alt.Y("mean:Q", scale=y_scale)),  # ty: ignore[unresolved-attribute]
            alt.Chart(pl.DataFrame({"y": [0.0]}))
            .mark_rule(color=RULE_GREY, strokeWidth=0.8)
            .encode(y=alt.Y("y:Q", scale=y_scale)),  # ty: ignore[unresolved-attribute]
        ]
        if sid == WALPOLE:
            marks = pl.DataFrame(
                {
                    "x": [utc(d) for d in (AGREEMENT_STARTS, SPLIT_DAY, STEP_DAY)],
                    "label": ["1 Dec 2021", "16 Aug 2026", "24 Oct 2026"],
                    "dy": [0, 0, 12],
                }
            )
            layers += [
                alt.Chart(marks)
                .mark_rule(color=RULE_GREY, strokeDash=[4, 3])
                .encode(x=alt.X("x:T", scale=t_scale)),  # ty: ignore[unresolved-attribute]
                alt.Chart(marks.filter(pl.col("dy") == 0))
                .mark_text(align="right", dx=-3, baseline="top", color=RULE_GREY, fontSize=10)
                .encode(x=alt.X("x:T", scale=t_scale), y=alt.value(3), text="label:N"),  # ty: ignore[unresolved-attribute]
            ]
        ids = " + ".join(data.ELEXON_IDS[sid])
        head = f"{data.GSP_NAMES[sid]}: NGED series {sid} minus Elexon {ids}" + (
            " (grey: the spells left out of the agreeing period)" if sid == WALPOLE else ""
        )
        panels.append(
            alt.layer(*layers).properties(
                width=WIDTH_PX,
                height=230,
                title=alt.Title(head, anchor="start", fontSize=11, fontWeight="normal"),
            )
        )
    return alt.vconcat(*panels, spacing=16).properties(
        title=title(
            "NGED minus Elexon, Dec 2019 to Dec 2026: Bicker Fen stays within a few MW throughout; "
            "Walpole stays within a few MW from 1 Dec 2021 to 15 Aug 2026 except two spells, and "
            "splits on 16 Aug 2026. Line: each UTC day's mean; band: the day's 5% to 95% range of "
            "half-hours; black rule: zero; dashed rules: 1 Dec 2021, 16 Aug 2026, and 24 Oct 2026. "
            "The y-axis is symmetric-logarithmic (linear within ±1 MW), so a few MW and a few "
            "hundred MW both show."
        )
    )


def main() -> None:
    """Write the three agreement figures and `agreement.txt`."""
    pairs = {sid: data.paired(series_id=sid) for sid in (WALPOLE, BICKER_FEN)}
    agree = {sid: agreeing(frame=f, series_id=sid) for sid, f in pairs.items()}
    spells = [f"{a} to {b}" for a, b in WALPOLE_EPISODES]
    first = (
        f"Agreeing period: all of series 28; series 27 from {WALPOLE_AGREES[0]} to "
        f"{WALPOLE_AGREES[1]} less {spells}."
    )
    report: list[str] = [first]
    for sid, frame in pairs.items():
        report.append(summary(frame=agree[sid], label=f"series {sid} agreeing period"))
        report.append(summary(frame=frame, label=f"series {sid} whole history"))
    walpole = pairs[WALPOLE].with_columns(day=day_of("time"))
    report.append(
        summary(
            frame=walpole.filter(pl.col("day") < AGREEMENT_STARTS),
            label=f"series 27 before {AGREEMENT_STARTS}",
        )
    )
    for start, end in WALPOLE_EPISODES:
        report.append(
            summary(
                frame=walpole.filter(pl.col("day").is_between(start, end)),
                label=f"series 27 spell {start} to {end}",
            )
        )
    days = (
        pairs[BICKER_FEN]
        .group_by(day=day_of("time"))
        .agg(worst=pl.col("diff").abs().max())
        .filter(pl.col("worst") > OUTLIER_MW)
        .sort("day")
    )
    report.append(
        f"series 28 days with a half-hour beyond {OUTLIER_MW:.0f} MW: {days.height}: "
        + ", ".join(f"{d} ({w:.0f})" for d, w in days.iter_rows())
    )
    biggest = agree[WALPOLE].sort(pl.col("elexon").abs(), descending=True).row(0, named=True)
    peak_day = biggest["time"].date()
    peak_monday = peak_day - timedelta(days=peak_day.weekday())
    report.append(
        f"Walpole's largest agreeing-period flow: {biggest['elexon']:.1f} MW at {biggest['time']}"
    )
    weeks = [*WEEKS, ("week of Walpole's largest flow", peak_monday)]
    for label, monday in weeks:
        for sid, frame in pairs.items():
            w = frame.filter(
                pl.col("time").is_between(
                    utc(monday), utc(monday + timedelta(days=7)), closed="right"
                )
            )
            report.append(
                f"{label} from {monday}, series {sid}: {w.height} half-hours, mean diff "
                f"{w['diff'].mean():.2f}, range {w['diff'].min():.2f} to {w['diff'].max():.2f} MW"
            )
    (OUT / "agreement.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    weeks_figure(pairs=pairs, weeks=weeks).save(str(DOCS / "figures/agree_weeks.svg"))
    scatter_figure(agree=agree).save(str(DOCS / "figures/agree_scatter.svg"))
    history_figure(pairs=pairs).save(str(DOCS / "figures/difference_history.svg"))


if __name__ == "__main__":
    main()
