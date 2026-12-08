"""Experiment 769: draw the Walpole step figures and print every number the page quotes.

Writes `figures/step_window.svg` (half-hourly and daily mean, 2026-10-10 to 2026-11-09) and
`figures/context.svg` (daily means, 2026-07-01 to 2026-11-30) under the experiment's docs folder,
and `report.txt` under the experiment's data folder. Run with `DATA_PATH_INTERNAL` set, then run
every SVG through `npx svgo@4 --multipass --precision=1 --final-newline`.
"""

import textwrap
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

import altair as alt
import e00769_data as data
import plotting.ocf_theme as ocf
import polars as pl
from studies.charts import CONTENT_WIDTH_PX
from studies.sources import ML_EXPERIMENTS_DATA_DIR

DOCS: Final = (
    Path(__file__).resolve().parents[2]
    / "docs/ml-experiments/00769-walpole-series-27-step-versus-elexon"
)
OUT: Final = ML_EXPERIMENTS_DATA_DIR / "00769-walpole-series-27-step-versus-elexon"
STEP_DAY: Final = date(2026, 10, 24)
SPLIT_DAY: Final = date(2026, 8, 16)
BEFORE: Final = (date(2026, 10, 10), date(2026, 10, 23))
AFTER: Final = (date(2026, 10, 24), date(2026, 11, 9))
CONTEXT: Final = (date(2026, 7, 1), date(2026, 11, 30))
SERIES: Final = {
    "nged": ("NGED series 27 (Walpole)", ocf.BRAND_ORANGE),
    "elexon_sum": ("Elexon WALP_1 + WALP_B", ocf.DATA_BLUE),
    "walp_1": ("Elexon WALP_1 alone", ocf.DATA_SKY),
    "walp_b": ("Elexon WALP_B alone", ocf.DATA_GREEN),
}
"""Each plotted column's legend label and colour; the two compared series are orange and blue."""
STROKE_WIDTHS: Final = {"nged": 3.0, "elexon_sum": 1.3, "walp_1": 0.9, "walp_b": 0.9}
"""Line widths: NGED's series thick and drawn first, so the thinner Elexon sum shows on it."""
STROKE_DASHES: Final = {"nged": [1, 0], "elexon_sum": [1, 0], "walp_1": [1, 0], "walp_b": [4, 2]}
"""Dash patterns: `WALP_B` is dashed, because Data Sky and Data Green differ little in lightness."""
DRAW_ORDER: Final = ("walp_1", "walp_b", "nged", "elexon_sum")
LABELS: Final = [label for label, _ in SERIES.values()]
COLOURS: Final = [colour for _, colour in SERIES.values()]
RUN_CHANGES: Final = (
    (date(2026, 8, 18), "R1"),
    (date(2026, 10, 21), "SF"),
    (date(2026, 11, 17), "II"),
)
"""The first UTC day of each Elexon run type, labelled with the run type's code."""
RULE_GREY: Final = "#555555"
ONE_ESTIMATED: Final = ocf.GREY_2
"""Background shade where Elexon estimated `WALP_1` only."""
BOTH_ESTIMATED: Final = ocf.GREY_3
"""Background shade where Elexon estimated both `WALP_1` and `WALP_B`."""
FIG_HEIGHT_PX: Final = 200
TITLE_CHARACTERS: Final = 112
"""Characters per title line that fit the 680-pixel plot area at 11-point type."""


def utc(day: date) -> datetime:
    """Return UTC midnight at the start of `day`, so Vega reads every stamp on one UTC clock."""
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


def time_x(*, field: str, title: str | None, domain: tuple[date, date] | None = None) -> alt.X:
    """Return a UTC time axis labelled day and month, optionally pinned to `domain`."""
    scale = (
        alt.Scale(type="utc")
        if domain is None
        else alt.Scale(type="utc", domain=[utc(domain[0]).isoformat(), utc(domain[1]).isoformat()])
    )
    return alt.X(field, title=title, scale=scale, axis=alt.Axis(format="%-d %b", labelOverlap=True))


def title(text: str) -> alt.Title:
    """Return a left-aligned title wrapped to the plot area's width."""
    return alt.Title(
        textwrap.wrap(text, TITLE_CHARACTERS), anchor="start", fontSize=11, fontWeight="normal"
    )


def long_form(*, frame: pl.DataFrame, time_column: str) -> pl.DataFrame:
    """Return the four series stacked, with a readable label for each."""
    return frame.unpivot(
        on=list(SERIES), index=time_column, variable_name="key", value_name="mw"
    ).with_columns(series=pl.col("key").replace_strict({k: v[0] for k, v in SERIES.items()}))


def daily(*, half_hours: pl.DataFrame) -> pl.DataFrame:
    """Return each UTC day's mean MW (period-start day), for days with all 48 half-hours present."""
    complete = half_hours.drop_nulls(subset=list(SERIES)).with_columns(
        day=(pl.col("time") - pl.duration(minutes=30)).dt.date()
    )
    return (
        complete.group_by("day")
        .agg(pl.col(*SERIES).mean(), n=pl.len(), run=pl.col("run").first())
        .filter(pl.col("n") == 48)
        .sort("day")
    )


def lines(
    *, frame: pl.DataFrame, x: alt.X, y_title: str, height: int, width: int
) -> alt.LayerChart:
    """Draw the four series as lines: the components thin, NGED's thick, the Elexon sum on top."""
    legend = alt.Legend(title=None, orient="top", columns=4, symbolType="stroke", symbolSize=300)
    color = alt.Color("series:N", scale=alt.Scale(domain=LABELS, range=COLOURS), legend=legend)
    width_scale = alt.Scale(domain=LABELS, range=[STROKE_WIDTHS[k] for k in SERIES])
    dash_scale = alt.Scale(domain=LABELS, range=[STROKE_DASHES[k] for k in SERIES])
    layers = [
        alt.Chart(frame.filter(pl.col("key") == key))
        .mark_line(aria=False)
        .encode(  # ty: ignore[missing-attribute]
            x=x,
            y=alt.Y("mw:Q", title=y_title),
            color=color,
            strokeWidth=alt.StrokeWidth("series:N", scale=width_scale, legend=legend),
            strokeDash=alt.StrokeDash("series:N", scale=dash_scale, legend=legend),
        )
        for key in DRAW_ORDER
    ]
    return alt.LayerChart(layer=layers, width=width, height=height)


def estimate_shading(*, start: datetime, end: datetime) -> alt.LayerChart:
    """Shade the spans between `start` and `end` where Elexon estimated `WALP_1` or both ids.

    In both windows `main` draws, every `WALP_B` span lies inside a `WALP_1` span, so the darker
    shade drawn over a `WALP_B` span marks the half-hours where both ids are estimated.
    """
    layers = []
    for gsp, fill in (("WALP_1", ONE_ESTIMATED), ("WALP_B", BOTH_ESTIMATED)):
        spans = data.estimated_spells(gsp=gsp, min_hours=12)
        frame = pl.DataFrame(
            {"a": [max(a, start) for a, _ in spans], "b": [min(b, end) for _, b in spans]},
            schema={"a": pl.Datetime("us", "UTC"), "b": pl.Datetime("us", "UTC")},
        ).filter(pl.col("a") < pl.col("b"))
        layers.append(
            alt.Chart(frame)
            .mark_rect(color=fill, aria=False)
            .encode(x=alt.X("a:T", scale=alt.Scale(type="utc")), x2="b:T")  # ty: ignore[missing-attribute]
        )
    return alt.LayerChart(layer=layers)


def rules(*, days: list[date], dash: list[int]) -> alt.Chart:
    """Return grey vertical rules at UTC midnight starting each of `days`."""
    return (
        alt.Chart(pl.DataFrame({"x": [utc(d) for d in days]}))
        .mark_rule(color=RULE_GREY, strokeDash=dash)
        .encode(x=alt.X("x:T", scale=alt.Scale(type="utc")))  # ty: ignore[missing-attribute]
    )


def write_report(*, half: pl.DataFrame, day: pl.DataFrame) -> None:
    """Print every number the page quotes, and write the lines to `report.txt`."""
    report: list[str] = []
    both = half.drop_nulls(subset=list(SERIES)).with_columns(
        day=(pl.col("time") - pl.duration(minutes=30)).dt.date()
    )
    for name, (start, end) in {"before": BEFORE, "after": AFTER}.items():
        w = both.filter(pl.col("day").is_between(start, end))
        means = w.select(pl.col(*SERIES).mean())
        report.append(
            f"{name} {start} to {end}: {w.height} half-hours with all four series present"
        )
        for key, (label, _) in SERIES.items():
            report.append(f"  mean of the half-hours, {label}: {means[key][0]:.1f} MW")
        report.append(
            f"  Elexon sum minus NGED: {means['elexon_sum'][0] - means['nged'][0]:.1f} MW"
        )
        report.append(f"  run types: {sorted(set(w['run']))}")
    window_days = pl.date_range(BEFORE[0], AFTER[1], eager=True)
    report.append(
        "days of the window without 48 complete half-hours: "
        f"{sorted(set(window_days) - set(day['day']))}"
    )
    report.append("daily means, 2026-10-10 to 2026-11-09 (MW):")
    report.append(
        day.filter(pl.col("day").is_between(BEFORE[0], AFTER[1]))
        .select("day", pl.col(*SERIES).round(1), "run")
        .write_csv()
    )
    report.append(
        "half-hours in the window with all four series: "
        f"{both.filter(pl.col('day').is_between(BEFORE[0], AFTER[1])).height}"
    )
    report.append(
        f"last NGED half-hour {half.drop_nulls('nged')['time'].max()}, "
        f"last Elexon half-hour {half.drop_nulls('elexon_sum')['time'].max()}"
    )
    after_days = day.filter(pl.col("day") >= STEP_DAY)
    report.append(
        f"daily means of NGED series 27 from {STEP_DAY} to {after_days['day'].max()}: min "
        f"{after_days['nged'].min():.1f}, max {after_days['nged'].max():.1f} MW; "
        "days at or below 0 MW: "
        f"{after_days.filter(pl.col('nged') <= 0).height} of {after_days.height}"
    )
    report.append("series 27 minus the Elexon sum, by period (daily means, MW):")
    gap = day.with_columns(gap=pl.col("nged") - pl.col("elexon_sum"))
    for label, start, end in (
        ("2025", date(2025, 1, 1), date(2025, 12, 31)),
        ("1 Jul to 15 Aug 2026", date(2026, 7, 1), date(2026, 8, 15)),
        ("16 Aug to 9 Oct 2026", date(2026, 8, 16), date(2026, 10, 9)),
        ("10 to 23 Oct 2026", BEFORE[0], BEFORE[1]),
        ("24 Oct to 9 Nov 2026", AFTER[0], AFTER[1]),
    ):
        g = gap.filter(pl.col("day").is_between(start, end))
        report.append(
            f"  {label}: {g.height} days, mean {g['gap'].mean():.1f}, mean absolute "
            f"{g['gap'].abs().mean():.1f}, standard deviation {g['gap'].std():.1f}"
        )
    for label, start, end in (
        ("1 Jul to 15 Aug 2026", date(2026, 7, 1), date(2026, 8, 15)),
        ("16 Aug to 9 Oct 2026", date(2026, 8, 16), date(2026, 10, 9)),
        ("10 to 23 Oct 2026", BEFORE[0], BEFORE[1]),
        ("24 Oct to 9 Nov 2026", AFTER[0], AFTER[1]),
    ):
        w = both.filter(pl.col("day").is_between(start, end))
        report.append(
            f"  half-hourly correlation, {label}: "
            f"{w.select(pl.corr('nged', 'elexon_sum')).item():.2f}"
        )
    first = both.filter(pl.col("day") >= date(2026, 8, 15)).with_columns(
        gap=pl.col("nged") - pl.col("elexon_sum")
    )
    report.append("half-hourly gap, 15 to 17 Aug 2026 (UTC period end), every 6 hours:")
    report.append(
        first.filter(pl.col("day") <= date(2026, 8, 17), pl.col("time").dt.minute() == 0)
        .filter(pl.col("time").dt.hour() % 6 == 0)
        .select("time", pl.col("gap").round(1), "run")
        .write_csv()
    )
    monthly = (
        gap.filter(pl.col("day") >= date(2026, 8, 1))
        .group_by(month=pl.col("day").dt.month())
        .agg(pl.col("gap").mean())
        .sort("month")
    )
    report.append(
        "monthly mean gap, Aug to Nov 2026 (MW): "
        + ", ".join(f"month {m}: {g:.1f}" for m, g in monthly.iter_rows())
    )
    sum_after = day.filter(pl.col("day") >= STEP_DAY)["elexon_sum"]
    report.append(
        f"Elexon sum daily mean from {STEP_DAY}: min {sum_after.min():.1f}, "
        f"max {sum_after.max():.1f}"
    )
    below = day.filter(pl.col("day").is_between(date(2026, 10, 30), date(2026, 11, 11)))
    report.append(
        f"series 27 daily mean 30 Oct to 11 Nov: max {below['nged'].max():.1f} MW "
        f"over {below.height} days"
    )
    later = day.filter(pl.col("day") >= date(2026, 11, 12))
    report.append(
        f"series 27 daily mean from 12 Nov to {later['day'].max()}: min {later['nged'].min():.1f}, "
        f"max {later['nged'].max():.1f}"
    )
    nged_4 = half.filter(pl.col("time").dt.date() == date(2026, 11, 4)).drop_nulls("nged").height
    report.append(f"NGED half-hours stamped 4 Nov (UTC): {nged_4}")
    ctx = day.filter(pl.col("day").is_between(*CONTEXT))
    report.append(
        f"context: {ctx.height} complete days from {ctx['day'].min()} to {ctx['day'].max()}"
    )
    for start, end in (
        (date(2026, 7, 1), date(2026, 10, 9)),
        (date(2026, 12, 1), date(2026, 12, 5)),
    ):
        w = day.filter(pl.col("day").is_between(start, end))
        if w.height:
            m = w.select(pl.col(*SERIES).mean())
            report.append(
                f"mean of daily means {start} to {end} ({w.height} days): "
                + ", ".join(f"{SERIES[k][0]} {m[k][0]:.1f}" for k in SERIES)
            )
    report.append("half-hours Elexon estimated (latest run), runs of consecutive half-hours (UTC):")
    for gsp in ("WALP_1", "WALP_B", "BICF_1"):
        report.extend(
            f"  {gsp}: {a} to {b} ({(b - a) / timedelta(minutes=30):.0f} half-hours)"
            for a, b in data.estimated_spells(gsp=gsp)
        )
    for label, start, end in (
        ("1 Jul to 15 Aug 2026", date(2026, 7, 1), date(2026, 8, 15)),
        ("16 Aug to 9 Oct 2026", date(2026, 8, 16), date(2026, 10, 9)),
        ("10 to 23 Oct 2026", BEFORE[0], BEFORE[1]),
        ("24 Oct to 9 Nov 2026", AFTER[0], AFTER[1]),
    ):
        w = both.filter(pl.col("day").is_between(start, end))
        report.append(
            f"  share estimated, {label}: WALP_1 {w['walp_1_estimated'].mean():.3f}, "
            f"WALP_B {w['walp_b_estimated'].mean():.3f}"
        )
    (OUT / "report.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))


def main() -> None:
    """Draw both figures and write the report."""
    DOCS.joinpath("figures").mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    half = data.half_hourly()
    day = daily(half_hours=half)
    width = CONTENT_WIDTH_PX - 70
    write_report(half=half, day=day)

    # Figure 1: the 30-day window. Both panels share one UTC axis; a daily mean sits at noon.
    domain = (BEFORE[0], AFTER[1] + timedelta(days=1))
    hh = half.filter(
        pl.col("time").is_between(utc(domain[0]), utc(domain[1]), closed="right")
    ).select("time", *SERIES)
    top = lines(
        frame=long_form(frame=hh, time_column="time"),
        x=time_x(
            field="time:T", title="Date (UTC; a half-hour is drawn at its end)", domain=domain
        ),
        y_title="Half-hourly power (MW)",
        height=FIG_HEIGHT_PX,
        width=width,
    )
    dd = (
        day.filter(pl.col("day").is_between(BEFORE[0], AFTER[1]))
        .select("day", *SERIES)
        .with_columns(
            pl.col("day").cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
            + pl.duration(hours=12)
        )
    )
    bottom = lines(
        frame=long_form(frame=dd, time_column="day"),
        x=time_x(field="day:T", title="Date (UTC; a daily mean is drawn at noon)", domain=domain),
        y_title="Daily mean power (MW)",
        height=FIG_HEIGHT_PX,
        width=width,
    )
    marks = rules(days=[STEP_DAY], dash=[4, 3]) + rules(days=[date(2026, 10, 21)], dash=[1, 3])
    shade = estimate_shading(start=utc(domain[0]), end=utc(domain[1]))
    fig1 = (
        alt.vconcat(shade + top + marks, shade + bottom + marks)
        .resolve_scale(color="shared")
        .properties(  # ty: ignore[missing-attribute]
            title=title(
                "Walpole, 10 Oct to 9 Nov 2026, in MW with import positive: NGED series 27 falls "
                "below Elexon's WALP_1 + WALP_B from 24 Oct (dashed rule), while the Elexon sum "
                "keeps its level. Elexon flags every WALP_1 value drawn here as estimated, not "
                "metered (light shading), and every WALP_B value from 15 Oct too (darker shading). "
                "Dotted rule: "
                "Elexon's run type changes from R1 to SF (initial settlement) on 21 Oct."
            )
        )
    )
    fig1.save(str(DOCS / "figures/step_window.svg"))

    # Figure 2: the wider view.
    wide = (
        day.filter(pl.col("day").is_between(*CONTEXT))
        .select("day", *SERIES)
        .with_columns(
            pl.col("day").cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
            + pl.duration(hours=12)
        )
    )
    base = lines(
        frame=long_form(frame=wide, time_column="day"),
        x=time_x(field="day:T", title="Date (UTC)"),
        y_title="Daily mean power (MW)",
        height=FIG_HEIGHT_PX + 40,
        width=width,
    )
    run_frame = pl.DataFrame(
        {"x": [utc(d) for d, _ in RUN_CHANGES], "label": [t for _, t in RUN_CHANGES]}
    )
    run_text = (
        alt.Chart(run_frame)
        .mark_text(align="left", dx=3, baseline="top", color=RULE_GREY, fontSize=10)
        .encode(x=alt.X("x:T", scale=alt.Scale(type="utc")), y=alt.value(2), text="label:N")  # ty: ignore[missing-attribute]
    )
    fig2 = (
        estimate_shading(start=utc(CONTEXT[0]), end=utc(CONTEXT[1] + timedelta(days=1)))
        + base
        + rules(days=[d for d, _ in RUN_CHANGES], dash=[1, 3])
        + run_text
        + rules(days=[SPLIT_DAY, STEP_DAY], dash=[4, 3])
    ).properties(
        title=title(
            "Walpole daily mean power, 1 Jul to 30 Nov 2026, in MW with import positive: NGED "
            "series 27 lies on Elexon's WALP_1 + WALP_B until 15 Aug, runs above it from 16 Aug, "
            "and falls below it from 24 Oct (dashed rules). Shading: Elexon flags WALP_1 as "
            "estimated, not metered, from 16 Aug, and WALP_B too from 15 Oct (darker). Dotted "
            "rules: Elexon's run type changes, labelled with the new run (R2 before 18 Aug). "
            "Missing days are bridged."
        )
    )
    fig2.save(str(DOCS / "figures/context.svg"))


if __name__ == "__main__":
    main()
