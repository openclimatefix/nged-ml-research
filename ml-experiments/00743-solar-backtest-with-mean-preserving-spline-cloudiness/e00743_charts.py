"""Draw experiment 743's charts: does the spline make the forecast smoother than arm I?

Run after the fits, the export, and `e00743_score.py` (chart 3 reads its `edge_profile.csv`). The
charts go to `<data folder>/charts/` as SVG and PNG. They follow the repository's anonymisation
rule for NGED's metered generators: the farm is named by experiment 742's private label (read
only, never drawn here), power is a share of capacity, there is no generator name or id, no axis
or caption carries a calendar date, and marks carry no accessibility text.

The example days follow experiment 742's pre-registered rule (`e00742_charts.choose_days`, whose
docstring holds it): the farm labelled "A", candidate days from 2025-11-02 to 2026-06-30 with at
least 95% of the observed half-hours between 04:00 and 20:00 UTC, and the sunny, broken-cloud, and
overcast days at the 5/6, 3/6, and 1/6 quantiles of the daily clear-sky index, plus a second
broken-cloud day chosen by the variability of observed power.

Chart 1: for each example day, the day-ahead q50 and q05-q95 band of arm I and arm S (each the
ten-seed export) over the observed power, with a rule at 09, 12, and 15 UTC. Chart 2: for the
same runs, 9 of the 51 members' half-hour shortwave input and the member mean, arm I against arm
S; the chart recomputes
both from the NWP store and asserts that the means equal the stored `ghi_mean` of each arm's
inputs. Chart 3: the mean absolute half-hour change in q50 by time of day for experiment 666, arm
I, arm S, and observed power.

    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-*:ml-experiments/00743-* \
        <python> e00743_charts.py [--label A | --site F] [--days 2025-10-02 ...]
"""

import argparse
import os
from datetime import UTC, date, datetime, timedelta
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import altair as alt
import e00742_charts as e742  # ty: ignore[unresolved-import]
import e00742_common as e742_paths  # ty: ignore[unresolved-import]
import e00742_solar_inputs as e742_inputs  # ty: ignore[unresolved-import]
import e00743_common as paths
import e00743_solar_inputs as inputs
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl
from studies.pv_dataset import pv_sites

from studies import charts

LABELS: Final[dict[str, str]] = {
    "e666": "Experiment 666",
    "I": "Arm I (production's upsampler)",
    "S": "Arm S (mean-preserving spline)",
    "observed": "Observed power",
}
COLOURS: Final[dict[str, str]] = {
    "e666": ocf.DATA_SKY,
    "I": ocf.DATA_BLUE,
    "S": ocf.BRAND_ORANGE,
    "observed": ocf.BLACK_1,
}
BAND_COLOURS: Final[dict[str, str]] = {"I": ocf.DATA_BLUE_LIGHT, "S": ocf.BRAND_ORANGE_LIGHT}
SHOWN_MEMBERS: Final[tuple[int, ...]] = tuple(range(0, 51, 6))


def legend() -> alt.Legend:
    """Return the top legend with untruncated labels."""
    return alt.Legend(title=None, orient="top", labelLimit=0)


def rules() -> alt.Chart:
    """Return the dashed rules at the 3-hour window edges 09, 12, and 15 UTC."""
    return (
        alt.Chart(pl.DataFrame({"hour": [float(h) for h in e742.EDGE_HOURS]}))
        .mark_rule(color=ocf.BLACK_1, opacity=0.5, strokeDash=list(charts.DASH), aria=False)
        .encode(x="hour:Q")  # ty: ignore[unresolved-attribute]
    )


def forecast_panel(*, forecast: pl.DataFrame, observed: pl.DataFrame, title: str) -> charts.Panel:
    """Return one example day's panel: both arms' q50 lines and bands, observed power, rules."""
    shown = ("I", "S", "observed")
    colours = alt.Scale(domain=[LABELS[a] for a in shown], range=[COLOURS[a] for a in shown])
    x = e742.hour_axis(
        domain=(e742.DAY_FIRST_HOUR, e742.DAY_LAST_HOUR),
        values=[4, 8, 12, 16, 20],
        title=e742.MIDDLE_TITLE,
    )
    y = alt.Y("value:Q", title="Share of capacity", scale=alt.Scale(domain=[0, 1], clamp=True))
    bands = [
        alt.Chart(forecast.filter(pl.col("arm") == name))
        .mark_area(opacity=0.35, color=BAND_COLOURS[name], clip=True, aria=False)
        .encode(x=x, y=alt.Y("q05:Q", scale=alt.Scale(domain=[0, 1], clamp=True)), y2="q95:Q")  # ty: ignore[unresolved-attribute]
        for name in ("I", "S")
    ]
    lines = pl.concat(
        [
            forecast.select(arm=pl.col("arm").replace(LABELS), hour="hour", value="q50"),
            observed.select(arm=pl.lit(LABELS["observed"]), hour="hour", value="observed"),
        ]
    ).drop_nulls()
    line = (
        alt.Chart(lines)
        .mark_line(clip=True, aria=False, strokeWidth=1.8)
        .encode(  # ty: ignore[unresolved-attribute]
            x=x, y=y, color=alt.Color("arm:N", scale=colours, legend=legend()), detail="arm:N"
        )
    )
    return alt.layer(*bands, line, rules()).properties(
        width=charts.CONTENT_WIDTH_PX - 90, height=e742.PANEL_HEIGHT_PX, title=title
    )


def member_ghi(
    *, row: dict, day: date, keys: pl.DataFrame, ghi_p: np.ndarray
) -> dict[str, pl.DataFrame]:
    """Return arm I's and arm S's member half-hour shortwave for the day's day-ahead run."""
    run = datetime(day.year, day.month, day.day, tzinfo=UTC) - timedelta(days=1)
    start = run + timedelta(days=1)
    run_keys = keys.filter(pl.col("init_time") == run)
    arguments = {
        "ghi_p": ghi_p,
        "keys": run_keys,
        "time_series_id": row["time_series_id"],
        "latitude": row["latitude"],
        "longitude": row["longitude"],
    }
    out = {}
    for arm, function in (("I", e742_inputs.resample_ghi), ("S", inputs.spline_resample_ghi)):
        ghi_keys, ghi_h = function(**arguments)
        chosen = ghi_keys.filter(
            (pl.col("time") > start + timedelta(hours=e742.DAY_FIRST_HOUR))
            & (pl.col("time") <= start + timedelta(hours=e742.DAY_LAST_HOUR))
        ).sort("time")
        values = ghi_h[chosen["gidx"].to_numpy()]
        out[arm] = pl.DataFrame(
            {
                "time": chosen["time"].repeat_by(51).explode(),
                "member": np.tile(np.arange(51), chosen.height),
                "ghi": values.reshape(-1),
            }
        ).with_columns(hour=e742.hours_of(column="time"))
    return out


def check_against_inputs(*, site: str, run: datetime, ghi: dict[str, pl.DataFrame]) -> None:
    """Assert that each arm's member mean equals the `ghi_mean` stored in that arm's inputs."""
    for arm, folder in (("I", e742_paths.inputs_dir(arm="I")), ("S", paths.INPUTS_DIR)):
        stored = (
            pl.read_parquet(folder / f"{site}.parquet")
            .filter(pl.col("init_time") == run)
            .select("time", "ghi_mean")
            .drop_nulls()
        )
        mean = ghi[arm].group_by("time").agg(value=pl.col("ghi").mean())
        joined = stored.join(mean, on="time", how="inner")
        assert joined.height > 0, f"arm {arm}: no half-hour in common with the stored inputs"
        worst = float(np.abs((joined["ghi_mean"] - joined["value"]).to_numpy()).max())
        assert worst < 1e-3, f"arm {arm}: member mean differs from the stored ghi_mean by {worst}"


def ghi_panel(*, ghi: dict[str, pl.DataFrame], title: str) -> charts.Panel:
    """Return one example day's panel of member shortwave, arm I against arm S."""
    colours = alt.Scale(domain=[LABELS["I"], LABELS["S"]], range=[COLOURS["I"], COLOURS["S"]])
    frame = pl.concat([ghi[a].with_columns(arm=pl.lit(LABELS[a])) for a in ("I", "S")])
    x = e742.hour_axis(
        domain=(e742.DAY_FIRST_HOUR, e742.DAY_LAST_HOUR),
        values=[4, 8, 12, 16, 20],
        title=e742.MIDDLE_TITLE,
    )
    y = alt.Y("ghi:Q", title="Shortwave (W/m2)")
    color = alt.Color("arm:N", scale=colours, legend=legend())
    members = (
        alt.Chart(
            frame.filter(pl.col("member").is_in(list(SHOWN_MEMBERS))).select(
                "arm", "hour", "member", "ghi"
            )
        )
        .mark_line(opacity=0.35, strokeWidth=0.8, clip=True, aria=False)
        .encode(x=x, y=y, color=color, detail=alt.Detail(["arm:N", "member:N"]))  # ty: ignore[unresolved-attribute]
    )
    mean = (
        alt.Chart(frame.group_by("arm", "hour").agg(ghi=pl.col("ghi").mean()))
        .mark_line(strokeWidth=2.2, clip=True, aria=False)
        .encode(x=x, y=y, color=color, detail="arm:N")  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(members, mean, rules()).properties(
        width=charts.CONTENT_WIDTH_PX - 90, height=e742.PANEL_HEIGHT_PX, title=title
    )


def profile_chart() -> charts.Panel:
    """Return chart 3: the mean absolute half-hour change in q50 by half-hour of day."""
    profile = pl.read_csv(paths.SCORE_DIR / "edge_profile.csv")
    shown = [name for name in ("e666", "I", "S", "observed") if name in profile.columns]
    long = (
        profile.unpivot(index="hhmm", on=shown, variable_name="source", value_name="change")
        .with_columns(
            hour=(pl.col("hhmm") - 30) / 60.0,
            arm=pl.col("source").replace(LABELS),
            change=pl.col("change") * 100,
        )
        .select("arm", "hour", "change")
    )
    minutes = profile["hhmm"].to_numpy() - 30
    domain = (float(minutes.min()) / 60.0 - 0.25, float(minutes.max()) / 60.0 + 0.25)
    x = e742.hour_axis(
        domain=domain,
        values=[9, 12, 15],
        title="Hour of day (UTC) of the boundary between the two half-hours compared",
    )
    color = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=[LABELS[a] for a in shown], range=[COLOURS[a] for a in shown]),
        legend=legend(),
    )
    y = alt.Y("change:Q", title="Mean absolute change (% of capacity)")
    line = (
        alt.Chart(long)
        .mark_line(point=True, aria=False, strokeWidth=1.8)
        .encode(x=x, y=y, color=color, detail="arm:N")  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(line, rules()).properties(width=charts.CONTENT_WIDTH_PX - 90, height=220)


def main() -> None:
    """Draw and save the three charts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", type=str, default="A", help="The private label of the farm.")
    parser.add_argument("--site", type=str, default=None, help="The farm by site code instead.")
    parser.add_argument("--days", type=str, nargs="+", default=None, help="Replace the day rule.")
    args = parser.parse_args()
    sites = pv_sites()
    labels = paths.farm_labels()
    if args.site is not None:
        row = sites.filter(pl.col("site") == args.site).row(0, named=True)
    else:
        by_label = {letter: series for series, letter in labels.items()}
        row = sites.filter(pl.col("time_series_id") == by_label[args.label]).row(0, named=True)
    label = f"Solar farm {labels[row['time_series_id']]}"
    observed = e742.observed_fraction(row=row)
    days = (
        e742.choose_days(observed=observed)
        if args.days is None
        else [date.fromisoformat(text) for text in args.days]
    )
    frames = {
        "I": pl.read_parquet(paths.I10_EXPORT_PATH),
        "S": pl.read_parquet(paths.EXPORT_PATH),
    }
    keys, ghi_p, _ = e742.native_runs(row=row, days=days)
    forecast_panels, ghi_panels = [], []
    for number, (day, name) in enumerate(zip(days, e742.DAY_NAMES, strict=False), start=1):
        title = f"Example day {number} ({name})"
        start = datetime(day.year, day.month, day.day, tzinfo=UTC)
        day_observed = observed.filter(
            (pl.col("valid_time") > start + timedelta(hours=e742.DAY_FIRST_HOUR))
            & (pl.col("valid_time") <= start + timedelta(hours=e742.DAY_LAST_HOUR))
        ).select(hour=e742.hours_of(), observed="observed")
        forecast_panels.append(
            forecast_panel(
                forecast=e742.forecast_day(row=row, day=day, frames=frames),
                observed=day_observed,
                title=title,
            )
        )
        ghi = member_ghi(row=row, day=day, keys=keys, ghi_p=ghi_p)
        check_against_inputs(site=row["site"], run=start - timedelta(days=1), ghi=ghi)
        ghi_panels.append(ghi_panel(ghi=ghi, title=title))
    folder = paths.CHART_DIR
    e742.save(
        folder=folder,
        chart=charts.figure(
            panels=forecast_panels,
            number=1,
            title="Day-ahead forecasts from production's upsampler and from the spline",
            subtitle=[
                (
                    f"{label}. Forecasts made at 12:00 UTC the previous day from that day's "
                    "00 UTC weather run, so the hours shown (04:00 to 20:00 UTC, daylight only) "
                    "sit 28 to 44 hours after the run. Line: median (q50). Shade: q05 to q95 "
                    "band. Black line: observed power. Each half-hour is drawn at its middle. "
                    "Dashed rules: 09, 12, and 15 UTC, where the weather forecast's 3-hour "
                    "windows meet. Power is a share of the farm's capacity."
                ),
            ],
            figure_planning=None,
        ),
        name="forecast_examples",
    )
    e742.save(
        folder=folder,
        chart=charts.figure(
            panels=ghi_panels,
            number=2,
            title="Half-hourly shortwave input from production's upsampler and from the spline",
            subtitle=[
                (
                    f"{label}. Half-hourly shortwave radiation (W/m2) fed to the network, from the "
                    "same 00 UTC runs as figure 1. Thin lines: 9 of the 51 ensemble members. Bold: "
                    "member mean. Each half-hour is drawn at its middle. Dashed rules: 09, 12, "
                    "and 15 UTC, where the 3-hour windows meet."
                ),
            ],
            figure_planning=None,
        ),
        name="shortwave_examples",
    )
    n_farms = frames["S"]["time_series_id"].n_unique()
    e742.save(
        folder=folder,
        chart=charts.figure(
            panels=[profile_chart()],
            number=3,
            title="Mean half-hour change in the median forecast, by time of day",
            subtitle=[
                (
                    "Mean absolute change in q50 between neighbouring half-hours, as a percentage "
                    "of each farm's capacity, drawn at the boundary between the two half-hours "
                    f"(UTC). {n_farms} solar farm{'s' if n_farms != 1 else ''}, forecasts up to "
                    "6 days ahead, valid times before July of the backtest year. Observed power "
                    "has no window structure. Dashed rules: 09, 12, and 15 UTC, where the 3-hour "
                    "windows meet."
                ),
            ],
            figure_planning=None,
        ),
        name="edge_profile",
    )


if __name__ == "__main__":
    main()
