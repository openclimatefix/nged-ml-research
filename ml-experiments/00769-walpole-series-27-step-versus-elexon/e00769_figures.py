"""Experiment 769: draw the Walpole step figures and print every number the page quotes.

Writes `figures/step_window.svg` (half-hourly and daily mean, 2026-10-10 to 2026-11-09) and
`figures/context.svg` (daily means, 2026-07-01 to 2026-11-30) under the experiment's docs folder,
and `report.txt` under the experiment's data folder. Run with `DATA_PATH_INTERNAL` set, then run
every SVG through `npx svgo@4 --multipass --precision=1 --final-newline`.
"""

import textwrap
from datetime import date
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
BEFORE: Final = (date(2026, 10, 10), date(2026, 10, 23))
AFTER: Final = (date(2026, 10, 24), date(2026, 11, 9))
CONTEXT: Final = (date(2026, 7, 1), date(2026, 11, 30))
SERIES: Final = {
    "nged": ("NGED series 27", ocf.BRAND_ORANGE),
    "elexon_sum": ("Elexon WALP_1 + WALP_B", ocf.DATA_PURPLE),
    "walp_1": ("Elexon WALP_1", ocf.DATA_BLUE),
    "walp_b": ("Elexon WALP_B", ocf.DATA_SKY),
}
LABELS: Final = [label for label, _ in SERIES.values()]
COLOURS: Final = [colour for _, colour in SERIES.values()]
RUN_CHANGES: Final = (
    (date(2026, 8, 18), "R1 from here"),
    (date(2026, 10, 21), "initial from here"),
    (date(2026, 11, 17), "interim"),
)
RULE_GREY: Final = "#555555"
FIG_HEIGHT_PX: Final = 200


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
    *, frame: pl.DataFrame, x: str, x_title: str, y_title: str, height: int, width: int
) -> alt.LayerChart:
    """Draw the four series as lines against `x`, with NGED's series on top and thicker."""
    encoding = {
        "x": alt.X(x, title=x_title, axis=alt.Axis(format="%-d %b", labelOverlap=True)),
        "y": alt.Y("mw:Q", title=y_title),
        "color": alt.Color(
            "series:N",
            scale=alt.Scale(domain=LABELS, range=COLOURS),
            legend=alt.Legend(title=None, orient="top", columns=2, symbolStrokeWidth=3),
        ),
    }
    elexon = (
        alt.Chart(frame.filter(pl.col("key") != "nged"))
        .mark_line(strokeWidth=1.3, aria=False)
        .encode(**encoding)  # ty: ignore[unresolved-attribute]
    )
    nged = (
        alt.Chart(frame.filter(pl.col("key") == "nged"))
        .mark_line(strokeWidth=2.2, aria=False)
        .encode(**encoding)  # ty: ignore[unresolved-attribute]
    )
    return (elexon + nged).properties(width=width, height=height)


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

    # Figure 1: the 30-day window.
    t0 = pl.datetime(BEFORE[0].year, BEFORE[0].month, BEFORE[0].day, time_zone="UTC")
    t1 = pl.datetime(AFTER[1].year, AFTER[1].month, AFTER[1].day, time_zone="UTC") + pl.duration(
        days=1
    )
    hh = (
        half.filter(pl.col("time").is_between(t0, t1))
        .select("time", *SERIES)
        .with_columns(pl.col("time").dt.replace_time_zone(None))
    )
    top = lines(
        frame=long_form(frame=hh, time_column="time"),
        x="time:T",
        x_title="Date (UTC, period end)",
        y_title="Half-hourly power (MW)",
        height=FIG_HEIGHT_PX,
        width=width,
    )
    dd = day.filter(pl.col("day").is_between(BEFORE[0], AFTER[1])).select("day", *SERIES)
    bottom = lines(
        frame=long_form(frame=dd.with_columns(pl.col("day").cast(pl.Datetime)), time_column="day"),
        x="day:T",
        x_title="Date (UTC)",
        y_title="Daily mean power (MW)",
        height=FIG_HEIGHT_PX,
        width=width,
    )
    step_rules = (
        alt.Chart(pl.DataFrame({"x": [STEP_DAY], "label": ["24 Oct"]}))
        .mark_rule(color=RULE_GREY, strokeDash=[4, 3])
        .encode(x="x:T")  # ty: ignore[unresolved-attribute]
    )
    run_rules = (
        alt.Chart(pl.DataFrame({"x": [date(2026, 10, 21)]}))
        .mark_rule(color=RULE_GREY, strokeDash=[1, 3])
        .encode(x="x:T")  # ty: ignore[unresolved-attribute]
    )
    fig1 = (
        alt.vconcat(top + step_rules + run_rules, bottom + step_rules + run_rules)
        .resolve_scale(color="shared")
        .properties(
            title=alt.Title(
                textwrap.wrap(
                    "Walpole grid supply point, 10 Oct to 9 Nov 2026: NGED series 27 against "
                    "Elexon's settled flows. Dashed rule: 24 Oct. Dotted rule: Elexon run type "
                    "changes from R1 to initial settlement. Import is positive.",
                    100,
                ),
                anchor="start",
                fontSize=11,
                fontWeight="normal",
            )
        )
    )
    fig1.save(str(DOCS / "figures/step_window.svg"))

    # Figure 2: the wider view.
    wide = (
        day.filter(pl.col("day").is_between(*CONTEXT))
        .select("day", *SERIES)
        .with_columns(pl.col("day").cast(pl.Datetime))
    )
    base = lines(
        frame=long_form(frame=wide, time_column="day"),
        x="day:T",
        x_title="Date (UTC)",
        y_title="Daily mean power (MW)",
        height=FIG_HEIGHT_PX + 40,
        width=width,
    )
    run_frame = pl.DataFrame(
        {"x": [d for d, _ in RUN_CHANGES], "label": [t for _, t in RUN_CHANGES]}
    )
    run_text = (
        alt.Chart(run_frame)
        .mark_text(align="left", dx=3, baseline="top", color=RULE_GREY, fontSize=10)
        .encode(x="x:T", y=alt.value(2), text="label:N")  # ty: ignore[unresolved-attribute]
    )
    run_rules2 = alt.Chart(run_frame).mark_rule(color=RULE_GREY, strokeDash=[1, 3]).encode(x="x:T")  # ty: ignore[unresolved-attribute]
    split = (
        alt.Chart(pl.DataFrame({"x": [date(2026, 8, 16)]}))
        .mark_rule(color=RULE_GREY, strokeDash=[4, 3])
        .encode(x="x:T")  # ty: ignore[unresolved-attribute]
    )
    step2 = (
        alt.Chart(pl.DataFrame({"x": [STEP_DAY]}))
        .mark_rule(color=RULE_GREY, strokeDash=[4, 3])
        .encode(x="x:T")  # ty: ignore[unresolved-attribute]
    )
    fig2 = (base + run_rules2 + run_text + split + step2).properties(
        title=alt.Title(
            textwrap.wrap(
                "Walpole daily mean power, 1 Jul to 30 Nov 2026. Dashed rules: 16 Aug and "
                "24 Oct. Dotted "
                "rules: Elexon run type changes (R2 before 18 Aug; then R1, initial "
                "settlement, interim information). Missing days are bridged.",
                100,
            ),
            anchor="start",
            fontSize=11,
            fontWeight="normal",
        )
    )
    fig2.save(str(DOCS / "figures/context.svg"))


if __name__ == "__main__":
    main()
