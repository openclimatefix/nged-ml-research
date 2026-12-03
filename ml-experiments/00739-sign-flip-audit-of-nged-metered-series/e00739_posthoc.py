"""Experiment 739: the post hoc checks of the events the pre-registered rule could not settle.

Every check here was chosen after the audit's results were seen, so every number it prints is
labelled post hoc on the page. Generators are printed under their anonymised labels, with power as
a share of their own 99th percentile and time counted from the flagged day.
"""

import datetime as dt
from typing import Final

import numpy as np
import polars as pl
from e00739_audit import KNOWN_FLIP_INSTANT, REPO_DATA_DIR, add_references, col, load_wide
from e00739_report import LABELS, read

RUN_SHARE: Final[float] = 0.5
"""A half-hour counts as part of a generator's run when its output exceeds this share of its own
99th percentile."""


def generator_event(*, frame: pl.DataFrame) -> None:
    """Describe the confirmed generator event: idle level, run level, and run length."""
    events = read("step_events")
    event = events.filter((pl.col("outcome") == "confirmed") & (pl.col("series_id") != 28)).row(
        0, named=True
    )
    series = event["series_id"]
    values = frame.select("time", x=pl.col(col(series)))
    scale = float(values["x"].abs().quantile(0.99))  # ty: ignore[invalid-argument-type]
    peak: dt.datetime = event["peak_day"]
    window = values.filter(
        pl.col("time").is_between(peak - dt.timedelta(days=10), peak + dt.timedelta(days=10))
    ).with_columns(share=pl.col("x") / scale, running=pl.col("x") / scale > RUN_SHARE)
    idle = window.filter(~pl.col("running"))["share"]
    run = window.filter(pl.col("running"))["share"]
    print(f"== {LABELS[series]}: the confirmed event outside series 28 (post hoc) ==")
    print(
        f"placed instant readings, share of own 99th pct: "
        f"{event['reading_before'] / scale:+.3f} -> {event['reading_after'] / scale:+.3f}"
    )
    print(f"idle half-hours: mean share {idle.mean():+.3f}, min {idle.min():+.3f}")
    print(f"run half-hours: mean share {run.mean():+.3f}, {run.len() / 48:.1f} days of running")
    run_mean = float(run.to_numpy().mean())
    idle_mean = float(idle.to_numpy().mean())
    print(f"ratio of run level to idle level (absolute): {abs(run_mean / idle_mean):.1f}")
    readings = values.filter(pl.col("x").is_not_null())
    print(f"share of all readings that are negative: {(readings['x'] < 0).mean():.2f}")


def walpole_cut_over(*, frame: pl.DataFrame) -> None:
    """Show series 27 around the cut-over: the readings and weekly correlations."""
    t = KNOWN_FLIP_INSTANT
    print("\n== Series 27 (Walpole 132kV) around the cut-over (post hoc) ==")
    print(
        frame.filter(
            pl.col("time").is_between(t - dt.timedelta(hours=1), t + dt.timedelta(hours=1))
        ).select("time", "s27", "s28")
    )
    for start in (t - dt.timedelta(days=14), t - dt.timedelta(days=7), t):
        week = frame.filter(
            pl.col("time").is_between(start, start + dt.timedelta(days=7), closed="left")
        ).drop_nulls(["s27", "s1", "mva_boston"])
        corr_bsp = np.corrcoef(week["s27"], week["s1"])[0, 1]
        corr_demand = np.corrcoef(week["s27"], week["mva_boston"])[0, 1]
        print(
            f"week from {start:%Y-%m-%d %H:%M}: corr with series 1 {corr_bsp:+.2f}, with the "
            f"Boston MVA sum {corr_demand:+.2f}, mean {week['s27'].mean():+.0f} MW, range "
            f"{week['s27'].min():.0f} to {week['s27'].max():.0f} MW"
        )
    monthly = read("monthly_tests").filter(
        (pl.col("series_id") == 27) & (pl.col("test").is_in(["D", "S"]))
    )
    for test in ("D", "S"):
        own = monthly.filter(pl.col("test") == test)
        print(
            f"series 27 {test}: {own.height} months, median {own['statistic'].median():+.2f}, "
            f"range {own['statistic'].min():+.2f} to {own['statistic'].max():+.2f}"
        )


def wrangle_profiles(*, frame: pl.DataFrame) -> None:
    """Show series 12 and 13's mean by hour of day in winter and summer, and zero stretches."""
    rows = frame.filter(pl.col("s12").is_not_null()).with_columns(
        season=pl.when(pl.col("time").dt.month().is_in([12, 1]))
        .then(pl.lit("Dec-Jan"))
        .when(pl.col("time").dt.month().is_in([6, 7]))
        .then(pl.lit("Jun-Jul")),
        hour=pl.col("time").dt.hour(),
    )
    print("\n== Series 12 (Wrangle T1) and 13 (Wrangle T2) (post hoc) ==")
    profile = (
        rows.drop_nulls("season")
        .filter(pl.col("hour").is_in([0, 3, 6, 9, 12, 15, 18, 21]))
        .group_by("season", "hour")
        .agg(pl.col("s12").mean().round(2), pl.col("s13").mean().round(2))
        .sort("season", "hour")
    )
    with pl.Config(tbl_rows=20):
        print(profile)
    by_year = rows.group_by(year=pl.col("time").dt.year()).agg(
        mean_12=pl.col("s12").mean().round(2),
        negative_12=(pl.col("s12") < 0).mean().round(2),
        zero_12=(pl.col("s12") == 0).mean().round(2),
        mean_13=pl.col("s13").mean().round(2),
    )
    print(by_year.sort("year"))


def cleaned_drops() -> None:
    """Count the flagged event days' half-hours that the cleaned table drops, and its start cut."""
    cleaned = pl.scan_delta(str(REPO_DATA_DIR / "NGED" / "cleaned_power_time_series.delta"))
    events = read("step_events").select(
        series_id=pl.col("series_id").cast(pl.Int32), day=pl.col("peak_day").dt.date()
    )
    on_event_days = (
        cleaned.with_columns(day=pl.col("time").dt.date())
        .join(events.lazy(), left_on=["time_series_id", "day"], right_on=["series_id", "day"])
        .select(dropped=pl.col("drop_reason").is_not_null().sum(), rows=pl.len())
        .collect()
    )
    start_cut = (
        cleaned.filter(pl.col("drop_reason") == "initial_analogue_noise")
        .group_by("time_series_id")
        .len()
        .collect()
    )
    print("== Cleaned table on the flagged event days (post hoc) ==")
    print(
        f"{events.height} event days: {on_event_days['rows'][0]} half-hours, "
        f"{on_event_days['dropped'][0]} dropped by the cleaned table"
    )
    print(
        f"start cut initial_analogue_noise: {start_cut.height} series, "
        f"{start_cut['len'].min()} to {start_cut['len'].max()} half-hours each"
    )


def main() -> None:
    """Print every post hoc check."""
    frame = add_references(wide=load_wide())
    generator_event(frame=frame)
    walpole_cut_over(frame=frame)
    wrangle_profiles(frame=frame)
    cleaned_drops()


if __name__ == "__main__":
    main()
