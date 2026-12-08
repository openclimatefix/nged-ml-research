"""Draw experiment 742's charts: do the new inputs make the forecast smoother?

Run after the full fits, the export, and `e00742_score.py` (chart 3 reads its `edge_profile.csv`).
The charts go to `<data folder>/charts/` as SVG; copy them to the experiment's docs folder after
looking at each rendered to PNG. All three charts follow the repository's anonymisation rule for
NGED's metered generators: farms are "Solar farm A", "Solar farm B", and so on, from the private
labels that `e00742_common.farm_labels` draws once from the operating system's entropy and keeps
under the private data folder (never the seeded labels of `studies.pv_dataset.pv_sites`, which the
public repository can recover). Power is a share of capacity with no megawatts, there is no
generator name or id, and no axis or caption carries a calendar date (only "example day N" and
hours UTC). Marks carry no accessibility text, because Vega would write each value into the SVG.

**The rule for the example days, fixed before any chart was looked at.** The chart farm is the
farm labelled "A" (override with `--label`). A candidate day is a calendar day D from
2025-11-02 to 2026-06-30 on which at least 95% of the farm's 32 observed half-hours that end between
04:00 and 20:00 UTC are present. The day's clear-sky index k is the observed energy over those
hours divided by the 90th percentile of that energy over the candidate days within 15 days of D.
Rank the candidate days by k. Example day 1 (sunny) is the day at the 5/6 quantile of k, example
day 2 (broken cloud) is the day at the 3/6 quantile, and example day 3 (overcast) is the day at the
1/6 quantile. Example day 4 (broken cloud, second) is, among the candidate days whose k lies
between the 1/3 and 2/3 quantiles, the day at the median of the mean absolute half-hour change of
observed power between 08:00 and 16:00 UTC (the next in that order if it is example day 2). Each
half-hour change is taken over the whole series sorted by time, between half-hours 30 minutes
apart, before the hours are filtered, so the first change of the window is not lost.

Chart 1: for each example day, the day-ahead q50 and q05-q95 band of experiment 666 and of one
arm of experiment 742 (`--arm`, the deliverable arm; the forecast with origin 12:00 UTC on the
previous day, from that day's 00 UTC run, so the valid times 04:00 to 20:00 sit 28 to 44 hours
after the run) over the observed power, with a rule at each of 09, 12, and 15 UTC. Each half-hour
is drawn at its middle, so the rules fall between the half-hours either side of each edge. Chart
2: for the same runs, the 51 members' half-hour shortwave input (W/m2), as experiment 666 built it
and as arms I and IX build it (the same in both arms), with the ensemble mean in bold. The chart
recomputes both from the NWP store and asserts that the means equal the `ghi_mean` stored in
experiment 666's and arm I's inputs. Chart 3: the mean absolute half-hour change in q50 by time of
day for experiment 666, arms I and IX, and observed power, each change drawn at the boundary
between the two half-hours it compares.

    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-* <python> e00742_charts.py \
        [--arm I] [--label A] [--reference <file>] [--days 2025-10-01 ...]

The charts go to `charts/<arm>/` in the data folder, so the runs for arms I and IX keep apart.
"""

import argparse
import os
import subprocess
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import altair as alt
import e00666_common as common
import e00666_solar_inputs as old
import e00742_common as paths
import e00742_solar_inputs as new
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl
from studies.power import scan_power
from studies.pv_dataset import pv_sites

from studies import charts

HEADLINE_FIRST_DAY: Final[date] = date(2025, 11, 2)
HEADLINE_LAST_DAY: Final[date] = date(2026, 6, 30)
DAY_FIRST_HOUR: Final[float] = 4.0
DAY_LAST_HOUR: Final[float] = 20.0
MIN_PRESENT_SHARE: Final[float] = 0.95
REFERENCE_WINDOW_DAYS: Final[int] = 15
EDGE_HOURS: Final[tuple[int, ...]] = (9, 12, 15)
ARM_LABELS: Final[dict[str, str]] = {
    "reference": "Experiment 666",
    "I": "Arm I",
    "IX": "Arm IX",
    "observed": "Observed power",
}
ARM_NOTES: Final[dict[str, str]] = {
    "I": "Arm I: shortwave from production's interpolating upsampler.",
    "IX": (
        "Arm IX: as arm I, with humidity, longwave, precipitation, and pressure also "
        "interpolated in time."
    ),
}
ARM_COLOURS: Final[dict[str, str]] = {
    "reference": ocf.BRAND_ORANGE,
    "I": ocf.DATA_BLUE,
    "IX": ocf.DATA_GREEN,
    "observed": ocf.BLACK_1,
}
BAND_COLOURS: Final[dict[str, str]] = {
    "reference": ocf.BRAND_ORANGE_LIGHT,
    "I": ocf.DATA_BLUE_LIGHT,
    "IX": ocf.DATA_GREEN_LIGHT,
}
PANEL_HEIGHT_PX: Final[int] = 150
SHOWN_MEMBERS: Final[tuple[int, ...]] = tuple(range(0, 51, 6))
DAY_NAMES: Final[tuple[str, ...]] = ("sunny", "broken cloud", "overcast", "broken cloud, second")


def hour_axis(*, domain: tuple[float, float], values: list[int], title: str) -> alt.X:
    """Return the x encoding of an hour-of-day axis with human divisions."""
    return alt.X(
        "hour:Q",
        title=title,
        scale=alt.Scale(domain=list(domain), nice=False),
        axis=alt.Axis(values=values, format="d"),
    )


MIDDLE_TITLE: Final[str] = "Hour of day (UTC), at the middle of the half-hour"


def hours_of(*, column: str = "valid_time", offset_hours: float = -0.25) -> pl.Expr:
    """Return the hour of day of the half-hour ending at `column`, shifted by `offset_hours`.

    The default places each half-hour at its middle, 15 minutes before its end.
    """
    return (
        pl.col(column).dt.hour().cast(pl.Float64)
        + pl.col(column).dt.minute().cast(pl.Float64) / 60.0
        + offset_hours
    )


def observed_fraction(*, row: dict) -> pl.DataFrame:
    """Return the farm's observed power as a share of capacity, with its valid time."""
    return (
        scan_power()
        .filter(pl.col("time_series_id") == row["time_series_id"])
        .select(
            valid_time="time",
            observed=pl.col("power").cast(pl.Float64) / row["effective_capacity_mw"],
        )
        .collect()
    )


def choose_days(*, observed: pl.DataFrame) -> list[date]:
    """Return the four example days by the rule in the module docstring."""
    hour = hours_of(offset_hours=0.0)
    daily = (
        observed.filter(hour.is_between(DAY_FIRST_HOUR + 0.5, DAY_LAST_HOUR))
        .with_columns(day=pl.col("valid_time").dt.date())
        .group_by("day")
        .agg(present=pl.col("observed").drop_nulls().len(), energy=pl.col("observed").sum())
        .filter(
            (pl.col("present") >= MIN_PRESENT_SHARE * 32)
            & pl.col("day").is_between(HEADLINE_FIRST_DAY, HEADLINE_LAST_DAY)
        )
        .sort("day")
    )
    days = daily["day"].to_list()
    energy = daily["energy"].to_numpy()
    reference = np.array(
        [
            np.quantile(
                energy[[abs((other - day).days) <= REFERENCE_WINDOW_DAYS for other in days]], 0.9
            )
            for day in days
        ]
    )
    index = energy / reference
    order = np.argsort(index, kind="stable")
    n = len(order)

    def at_quantile(q: float) -> int:
        return int(order[round(q * (n - 1))])

    picked = [at_quantile(5 / 6), at_quantile(3 / 6), at_quantile(1 / 6)]
    end_hour = hours_of(offset_hours=0.0)
    variability = (
        observed.sort("valid_time")
        .with_columns(
            step=pl.when(pl.col("valid_time").diff().dt.total_minutes() == 30).then(
                pl.col("observed").diff().abs()
            )
        )
        .filter(end_hour.is_between(8.0, 16.0))
        .with_columns(day=pl.col("valid_time").dt.date())
        .group_by("day")
        .agg(change=pl.col("step").mean())
    )
    change = np.array(
        [float(variability.filter(pl.col("day") == day)["change"].item() or 0.0) for day in days]
    )
    middle = list(order[round(n / 3) : round(2 * n / 3)])
    by_change = sorted(middle, key=lambda i: change[i])
    position = (len(by_change) - 1) // 2
    fourth = by_change[position]
    if fourth == picked[1]:
        fourth = by_change[position + 1]
    picked.append(int(fourth))
    for name, i in zip(DAY_NAMES, picked, strict=True):
        print(f"example day ({name}): clear-sky index {index[i]:.2f}", flush=True)
    return [days[i] for i in picked]


def forecast_day(*, row: dict, day: date, frames: dict[str, pl.DataFrame]) -> pl.DataFrame:
    """Return the day-ahead quantiles of both files for `day`, in shares of capacity, by hour."""
    origin = datetime(day.year, day.month, day.day, 12, tzinfo=UTC) - timedelta(days=1)
    start = datetime(day.year, day.month, day.day, tzinfo=UTC)
    pieces = []
    for arm, frame in frames.items():
        pieces.append(
            frame.filter(
                (pl.col("time_series_id") == row["time_series_id"])
                & (pl.col("power_fcst_init_time") == origin)
                & (pl.col("valid_time") > start + timedelta(hours=DAY_FIRST_HOUR))
                & (pl.col("valid_time") <= start + timedelta(hours=DAY_LAST_HOUR))
            ).select(
                arm=pl.lit(arm),
                hour=hours_of(),
                **{
                    q: pl.col(q).cast(pl.Float64) / row["effective_capacity_mw"]
                    for q in ("q05", "q50", "q95")
                },
            )
        )
    return pl.concat(pieces)


def forecast_panel(
    *, forecast: pl.DataFrame, observed: pl.DataFrame, title: str, arm: str
) -> charts.Panel:
    """Return one example day's panel: both q50 lines and bands, observed power, and edge rules."""
    shown = ("reference", arm, "observed")
    colours = alt.Scale(
        domain=[ARM_LABELS[a] for a in shown], range=[ARM_COLOURS[a] for a in shown]
    )
    x = hour_axis(
        domain=(DAY_FIRST_HOUR, DAY_LAST_HOUR), values=[4, 8, 12, 16, 20], title=MIDDLE_TITLE
    )
    y = alt.Y("value:Q", title="Share of capacity", scale=alt.Scale(domain=[0, 1], clamp=True))
    bands = [
        alt.Chart(forecast.filter(pl.col("arm") == name))
        .mark_area(opacity=0.35, color=BAND_COLOURS[name], clip=True, aria=False)
        .encode(x=x, y=alt.Y("q05:Q", scale=alt.Scale(domain=[0, 1], clamp=True)), y2="q95:Q")  # ty: ignore[unresolved-attribute]
        for name in ("reference", arm)
    ]
    edges = [
        alt.Chart(forecast.filter(pl.col("arm") == arm))
        .mark_line(
            clip=True, aria=False, strokeWidth=1.0, strokeDash=[3, 2], color=ARM_COLOURS[arm]
        )
        .encode(x=x, y=alt.Y(f"{q}:Q", scale=alt.Scale(domain=[0, 1], clamp=True)))  # ty: ignore[unresolved-attribute]
        for q in ("q05", "q95")
    ]
    lines = pl.concat(
        [
            forecast.select(arm=pl.col("arm").replace(ARM_LABELS), hour="hour", value="q50"),
            observed.select(arm=pl.lit(ARM_LABELS["observed"]), hour="hour", value="observed"),
        ]
    ).drop_nulls()
    line = (
        alt.Chart(lines)
        .mark_line(clip=True, aria=False, strokeWidth=1.8)
        .encode(  # ty: ignore[unresolved-attribute]
            x=x,
            y=y,
            color=alt.Color("arm:N", scale=colours, legend=alt.Legend(title=None, orient="top")),
            detail="arm:N",
        )
    )
    rules = (
        alt.Chart(pl.DataFrame({"hour": [float(h) for h in EDGE_HOURS]}))
        .mark_rule(color=ocf.BLACK_1, opacity=0.5, strokeDash=list(charts.DASH), aria=False)
        .encode(x="hour:Q")  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(*bands, *edges, line, rules).properties(
        width=charts.CONTENT_WIDTH_PX - 90, height=PANEL_HEIGHT_PX, title=title
    )


def native_runs(*, row: dict, days: list[date]) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """Return the farm's stamp keys of the example runs, the native shortwave, and the cell."""
    store_cells = (
        pl.scan_delta(old.NWP_URI)
        .filter(pl.col("init_time") == common.ENS_START)
        .select("h3_index")
        .unique()
        .collect()["h3_index"]
        .to_list()
    )
    cell = old.nearest_cell(latitude=row["latitude"], longitude=row["longitude"], cells=store_cells)
    keys, ghi_p, _, _ = old.read_members(cell=cell)
    runs = [datetime(d.year, d.month, d.day, tzinfo=UTC) - timedelta(days=1) for d in days]
    return keys.filter(pl.col("init_time").is_in(runs)), ghi_p, np.array(runs)


def member_ghi(
    *, row: dict, day: date, keys: pl.DataFrame, ghi_p: np.ndarray
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return experiment 666's and experiment 742's member half-hour shortwave for the day's run.

    Args:
        row: The farm's row of `pv_sites`, with `time_series_id`, `latitude`, and `longitude`.
        day: The example day; the run is the 00 UTC run of the day before.
        keys: The native stamps of the example runs, with `init_time`, `valid_time`, and `idx`.
        ghi_p: The native per-member shortwave (W/m2), one row per native stamp in `keys`.

    Returns:
        Two frames with `time`, `hour`, `member`, and `ghi`: the constant-index spreading first,
        the upsampler's second.
    """
    run = datetime(day.year, day.month, day.day, tzinfo=UTC) - timedelta(days=1)
    start = datetime(day.year, day.month, day.day, tzinfo=UTC)
    window = (pl.col("time") > start + timedelta(hours=DAY_FIRST_HOUR)) & (
        pl.col("time") <= start + timedelta(hours=DAY_LAST_HOUR)
    )
    grid = old.sun_grid(latitude=row["latitude"], longitude=row["longitude"]).filter(window)
    run_keys = keys.filter(pl.col("init_time") == run)
    spread = grid.join(
        run_keys.select(end3="valid_time", idx="idx"), on="end3", how="left", maintain_order="left"
    )
    assert spread["idx"].null_count() == 0, "a stamp of the example run is missing"
    scale = (spread["cosine"] / spread["mean_cosine3"]).to_numpy()
    old_ghi = ghi_p[spread["idx"].to_numpy()] * scale[:, None]
    ghi_keys, ghi_h = new.resample_ghi(
        ghi_p=ghi_p,
        keys=run_keys,
        time_series_id=row["time_series_id"],
        latitude=row["latitude"],
        longitude=row["longitude"],
    )
    positions = spread.select("time").join(
        ghi_keys.filter(pl.col("init_time") == run), on="time", how="left", maintain_order="left"
    )
    new_ghi = ghi_h[positions["gidx"].to_numpy()]
    out = [
        pl.DataFrame(
            {
                "time": spread["time"].repeat_by(51).explode(),
                "member": np.tile(np.arange(51), spread.height),
                "ghi": values.reshape(-1),
            }
        ).with_columns(hour=hours_of(column="time"))
        for values in (old_ghi, new_ghi)
    ]
    return out[0], out[1]


def check_against_inputs(
    *, site: str, run: datetime, spread: pl.DataFrame, upsampled: pl.DataFrame
) -> None:
    """Assert that the member means equal the `ghi_mean` stored in each experiment's inputs."""
    for label, frame, folder in (
        ("experiment 666", spread, common.SOLAR_DIR),
        ("arm I", upsampled, paths.inputs_dir(arm="I")),
    ):
        stored = (
            pl.read_parquet(folder / f"{site}.parquet")
            .filter(pl.col("init_time") == run)
            .select("time", "ghi_mean")
            .drop_nulls()
        )
        mean = frame.group_by("time").agg(ghi=pl.col("ghi").mean())
        joined = stored.join(mean, on="time", how="inner")
        assert joined.height > 0, f"{label}: no half-hour in common with the stored inputs"
        worst = float(np.abs((joined["ghi_mean"] - joined["ghi"]).to_numpy()).max())
        assert worst < 1e-3, f"{label}: member mean differs from the stored ghi_mean by {worst}"


def ghi_panel(*, spread: pl.DataFrame, upsampled: pl.DataFrame, title: str) -> charts.Panel:
    """Return one example day's panel of member shortwave, before and after."""
    arms = [ARM_LABELS["reference"], "Arms I and IX"]
    colours = alt.Scale(domain=arms, range=[ARM_COLOURS["reference"], ARM_COLOURS["I"]])
    frame = pl.concat(
        [
            spread.with_columns(arm=pl.lit(arms[0])),
            upsampled.with_columns(arm=pl.lit(arms[1])),
        ]
    )
    x = hour_axis(
        domain=(DAY_FIRST_HOUR, DAY_LAST_HOUR), values=[4, 8, 12, 16, 20], title=MIDDLE_TITLE
    )
    y = alt.Y("ghi:Q", title="Shortwave (W/m2)")
    color = alt.Color("arm:N", scale=colours, legend=alt.Legend(title=None, orient="top"))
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
    rules = (
        alt.Chart(pl.DataFrame({"hour": [float(h) for h in EDGE_HOURS]}))
        .mark_rule(color=ocf.BLACK_1, opacity=0.5, strokeDash=list(charts.DASH), aria=False)
        .encode(x="hour:Q")  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(members, mean, rules).properties(
        width=charts.CONTENT_WIDTH_PX - 90, height=PANEL_HEIGHT_PX, title=title
    )


def profile_chart() -> charts.Panel:
    """Return chart 3: the mean absolute half-hour change in q50 by half-hour of day."""
    profile = pl.read_csv(paths.SCORE_DIR / "edge_profile.csv")
    shown = [name for name in ARM_LABELS if name in profile.columns]
    long = (
        profile.unpivot(index="hhmm", on=shown, variable_name="source", value_name="change")
        .with_columns(
            hour=(pl.col("hhmm") - 30) / 60.0,
            arm=pl.col("source").replace(ARM_LABELS),
            change=pl.col("change") * 100,
        )
        .select("arm", "hour", "change")
    )
    minutes = profile["hhmm"].to_numpy() - 30
    domain = (float(minutes.min()) / 60.0 - 0.25, float(minutes.max()) / 60.0 + 0.25)
    x = hour_axis(
        domain=domain,
        values=[9, 12, 15],
        title="Hour of day (UTC) of the boundary between the two half-hours compared",
    )
    color = alt.Color(
        "arm:N",
        scale=alt.Scale(
            domain=[ARM_LABELS[a] for a in shown], range=[ARM_COLOURS[a] for a in shown]
        ),
        legend=alt.Legend(title=None, orient="top"),
    )
    y = alt.Y("change:Q", title="Mean absolute change (% of capacity)")
    line = (
        alt.Chart(long)
        .mark_line(point=True, aria=False, strokeWidth=1.8)
        .encode(x=x, y=y, color=color, detail="arm:N")  # ty: ignore[unresolved-attribute]
    )
    rules = (
        alt.Chart(pl.DataFrame({"hour": [float(h) for h in EDGE_HOURS]}))
        .mark_rule(color=ocf.BLACK_1, opacity=0.5, strokeDash=list(charts.DASH), aria=False)
        .encode(x="hour:Q")  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(line, rules).properties(width=charts.CONTENT_WIDTH_PX - 90, height=220)


def optimise(path: Path) -> None:
    """Run svgo on a figure and strip trailing whitespace."""
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=False,
    )
    text = path.read_text()
    path.write_text("\n".join(line.rstrip() for line in text.split("\n")))


def save(*, chart: alt.TopLevelMixin, name: str, folder: Path) -> None:
    """Write a chart as an optimised SVG and a PNG to check the render, and report its size."""
    folder.mkdir(parents=True, exist_ok=True)
    svg = folder / f"{name}.svg"
    chart.save(svg)
    chart.save(folder / f"{name}.png", scale_factor=1.0)
    optimise(svg)
    size = svg.stat().st_size
    assert size < 500_000, f"{name}.svg is {size:,} bytes, over the 500 KB limit"
    print(f"wrote {svg} ({size / 1000:.0f} KB)", flush=True)


def main() -> None:
    """Draw and save the three charts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=paths.BUILT_ARMS, default="I")
    parser.add_argument("--label", type=str, default="A", help="The private label of the farm.")
    parser.add_argument(
        "--site",
        type=str,
        default=None,
        help="The farm by `pv_sites`' site code instead of its label (a smoke test's one farm).",
    )
    parser.add_argument("--reference", type=Path, default=common.OUTPUT_DIR / "solar.parquet")
    parser.add_argument(
        "--days",
        type=str,
        nargs="+",
        default=None,
        help="Example days as ISO dates, replacing the rule (a smoke test passes them).",
    )
    args = parser.parse_args()
    sites = pv_sites()
    labels = paths.farm_labels(time_series_ids=sites["time_series_id"].to_list())
    by_label = {letter: series for series, letter in labels.items()}
    if args.site is not None:
        row = sites.filter(pl.col("site") == args.site).row(0, named=True)
    elif args.label in by_label:
        row = sites.filter(pl.col("time_series_id") == by_label[args.label]).row(0, named=True)
    else:
        msg = f"no farm has the label {args.label}"
        raise ValueError(msg)
    site = row["site"]
    label = f"Solar farm {labels[row['time_series_id']]}"
    observed = observed_fraction(row=row)
    days = (
        choose_days(observed=observed)
        if args.days is None
        else [date.fromisoformat(text) for text in args.days]
    )
    frames = {
        "reference": pl.read_parquet(args.reference),
        args.arm: pl.read_parquet(paths.export_path(arm=args.arm)),
    }
    forecast_panels, ghi_panels = [], []
    keys, ghi_p, _ = native_runs(row=row, days=days)
    for number, (day, name) in enumerate(zip(days, DAY_NAMES, strict=False), start=1):
        title = f"Example day {number} ({name})"
        start = datetime(day.year, day.month, day.day, tzinfo=UTC)
        day_observed = observed.filter(
            (pl.col("valid_time") > start + timedelta(hours=DAY_FIRST_HOUR))
            & (pl.col("valid_time") <= start + timedelta(hours=DAY_LAST_HOUR))
        ).select(hour=hours_of(), observed="observed")
        forecast_panels.append(
            forecast_panel(
                forecast=forecast_day(row=row, day=day, frames=frames),
                observed=day_observed,
                title=title,
                arm=args.arm,
            )
        )
        spread, upsampled = member_ghi(row=row, day=day, keys=keys, ghi_p=ghi_p)
        check_against_inputs(
            site=site, run=start - timedelta(days=1), spread=spread, upsampled=upsampled
        )
        ghi_panels.append(ghi_panel(spread=spread, upsampled=upsampled, title=title))
    save(
        folder=paths.CHART_DIR / args.arm,
        chart=charts.figure(
            panels=forecast_panels,
            number=1,
            title="Day-ahead forecasts before and after the change, on four example days",
            subtitle=[
                (
                    f"{label}. Forecasts made at 12:00 UTC the previous day from that day's "
                    "00 UTC weather run, so the hours shown (04:00 to 20:00 UTC, daylight only) "
                    "sit 28 to 44 hours after the run. Line: median (q50). Shade: q05 to q95 "
                    f"band; the {ARM_LABELS[args.arm]} band is also outlined with short dashes. "
                    "Black line: observed power. Each half-hour is drawn at its middle. "
                    "Long-dashed grey rules: 09, 12, and 15 UTC, where the weather forecast's "
                    "3-hour windows meet. Power is a share of the farm's capacity. "
                    f"{ARM_NOTES[args.arm]}"
                ),
            ],
            figure_planning=None,
        ),
        name="forecast_examples",
    )
    save(
        folder=paths.CHART_DIR / args.arm,
        chart=charts.figure(
            panels=ghi_panels,
            number=2,
            title="Half-hourly shortwave input before and after the change, on the same days",
            subtitle=[
                (
                    f"{label}. Half-hourly shortwave radiation (W/m2) fed to the network, from the "
                    "same 00 UTC runs as figure 1. Thin lines: 9 of the 51 ensemble members. Bold: "
                    "member mean. Each half-hour is drawn at its middle. Dashed rules: 09, 12, "
                    "and 15 UTC, where the 3-hour windows meet. Arms I and IX share this input, "
                    "from production's interpolating upsampler."
                ),
            ],
            figure_planning=None,
        ),
        name="shortwave_examples",
    )
    n_farms = pl.read_parquet(paths.export_path(arm=args.arm))["time_series_id"].n_unique()
    save(
        folder=paths.CHART_DIR / args.arm,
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
                    "is the reference with no window structure. Dashed rules: 09, 12, and 15 "
                    f"UTC, where the 3-hour windows meet. {ARM_NOTES['I']} {ARM_NOTES['IX']}"
                ),
            ],
            figure_planning=None,
        ),
        name="edge_profile",
    )


if __name__ == "__main__":
    main()
