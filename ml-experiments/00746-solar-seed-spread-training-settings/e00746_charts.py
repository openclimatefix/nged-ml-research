"""Draw experiment 746's charts from the fit histories, the fit files, and the score tables.

Run after `e00746_score.py` (chart 2 reads its `seed_scores.csv`). Each chart goes to the docs
folder as an SVG optimised with svgo (`--out-dir` redirects it; a smoke test passes its scratch
folder) and to the data folder's `charts/` as a PNG for checking the render. The charts follow the
repository's anonymisation rule for NGED's metered generators: the farm is named by experiment
742's private label ("Solar A" to "Solar F", read only), power is a share of capacity, there is no
generator name, identifier, capacity, or coordinate, no axis or caption carries a calendar date
(the captions say "one spring day of the backtest year"), and marks carry no accessibility text.

1. Training and stopping-window losses of one refit (`--refit`, default 2026-02-01) and three seeds
   (0 to 2) per run, one panel per run: the training loss, the raw weights' stopping-window loss,
   and, for the two runs that track it, the moving average's stopping-window loss. A labelled
   point marks the epoch each arm of the run keeps, on the loss curve that chose it.
2. Each seed's headline daylight CRPS per arm (a strip), with a bar from the mean minus to the mean
   plus one seed standard deviation.
3. A fan of the seeds' day-ahead q50 (seeds 0 to 19) for every arm, at one farm (`--label`) and one
   day (`--day`; the forecast made at 12:00 UTC the day before), over observed power.
4. The day-ahead forecast of the twenty-seed served forecast of arms B, E, CL, and K against
   observed power, at the same farm and origin: q50 with the q05 to q95 band.
5. The same forecasts over their whole 14-day horizon.

Run the script with these commands:

    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-*:ml-experiments/00746-* \
        <python> e00746_charts.py [--refit 2026-02-01] [--label A | --site F] [--day 2026-04-15] \
        [--seeds 0 1 2 ...] [--out-dir <folder>]
"""

import argparse
import json
import os
import sys
import traceback
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import altair as alt
import e00666_common as common
import e00742_charts as e742  # ty: ignore[unresolved-import]
import e00742_export as e742_export  # ty: ignore[unresolved-import]
import e00746_common as paths
import e00746_fit as fit
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl
from studies.power import scan_power
from studies.pv_dataset import pv_sites

from studies import charts

WIDTH_PX: Final[int] = charts.CONTENT_WIDTH_PX - 90
LOSS_LABELS: Final[dict[str, str]] = {
    "train": "Training loss",
    "stop_raw": "Stopping-window loss, raw weights",
    "stop_ema": "Stopping-window loss, moving average",
}
LOSS_COLOURS: Final[dict[str, str]] = {
    "train": ocf.DATA_SKY,
    "stop_raw": ocf.DATA_BLUE,
    "stop_ema": ocf.BRAND_ORANGE,
}
WEIGHTS_CURVE: Final[dict[str, str]] = {
    "raw_best": "stop_raw",
    "raw_last": "stop_raw",
    "ema_best": "stop_ema",
    "ema_last": "stop_ema",
}
RUN_TITLES: Final[dict[paths.RunName, str]] = {
    "constant": "Constant rate 2e-3, batch 2,048 (arms B, L, E, EL)",
    "cosine": "Cosine decay to 2e-5, batch 2,048 (arms C, CL, K)",
    "short": "Cosine decay over 8 epochs (arm S8)",
    "low": "Constant rate 5e-4 (arm LR5)",
    "large": "Rate 4e-3, batch 8,192, 80 epochs (arm G)",
}
GROUP_COLOURS: Final[dict[str, str]] = {
    "Benchmark (B)": ocf.DATA_BLUE,
    "Primary arm": ocf.BRAND_ORANGE,
    "Descriptive arm": ocf.DATA_SKY,
}
EXAMPLE_ARMS: Final[tuple[paths.ArmName, ...]] = ("B", "E", "CL", "K")
EXAMPLE_COLOURS: Final[dict[str, str]] = {
    "B": ocf.DATA_BLUE,
    "E": ocf.DATA_GREEN,
    "CL": ocf.DATA_PURPLE,
    "K": ocf.BRAND_ORANGE,
}
EXAMPLE_BANDS: Final[dict[str, str]] = {
    "B": ocf.DATA_BLUE_LIGHT,
    "E": ocf.DATA_GREEN_LIGHT,
    "CL": ocf.DATA_PURPLE_LIGHT,
    "K": ocf.BRAND_ORANGE_LIGHT,
}
FAN_HEIGHT_PX: Final[int] = 80
DAY_FIRST_HOUR: Final[float] = 4.0
DAY_LAST_HOUR: Final[float] = 20.0


def save(*, chart: alt.TopLevelMixin, name: str, out_dir: Path) -> None:
    """Write a chart as an optimised SVG to `out_dir` and a PNG to the data folder's charts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths.CHART_DIR.mkdir(parents=True, exist_ok=True)
    svg = out_dir / f"{name}.svg"
    chart.save(svg)
    chart.save(paths.CHART_DIR / f"{name}.png", scale_factor=1.0)
    e742.optimise(svg)
    size = svg.stat().st_size
    if size >= 500_000:
        msg = f"{name}.svg is {size:,} bytes, over the 500 KB limit"
        raise ValueError(msg)
    print(f"wrote {svg} ({size / 1000:.0f} KB)", flush=True)


def loss_panel(*, run: paths.RunName, refit: str, seeds: list[int]) -> charts.Panel:
    """Return one run's panel of losses against the epoch, with each arm's kept epoch marked."""
    settings = paths.RUNS[run]
    first_arm = next(iter(settings.arms))
    curves, marks = [], []
    for seed in seeds:
        path = paths.fit_dir(arm=first_arm) / f"refit={refit}_seed={seed}.json"
        history = json.loads(path.read_text())
        for kind in LOSS_LABELS:
            values = history.get(kind)
            if not values:
                continue
            curves.append(
                pl.DataFrame(
                    {
                        "epoch": list(range(1, len(values) + 1)),
                        "loss": values,
                        "kind": [LOSS_LABELS[kind]] * len(values),
                        "seed": [seed] * len(values),
                    }
                )
            )
        for arm, weights in settings.arms.items():
            epoch = fit.stored_epoch(weights=weights, history=history)
            curve = WEIGHTS_CURVE[weights]
            marks.append(
                {
                    "epoch": epoch,
                    "loss": history[curve][epoch - 1],
                    "kind": LOSS_LABELS[curve],
                    "arm": arm,
                }
            )
    frame = pl.concat(curves)
    shown = [LOSS_LABELS[k] for k in LOSS_LABELS if LOSS_LABELS[k] in set(frame["kind"])]
    colour = alt.Color(
        "kind:N",
        scale=alt.Scale(
            domain=list(LOSS_LABELS.values()), range=[LOSS_COLOURS[k] for k in LOSS_LABELS]
        ),
        legend=alt.Legend(title=None, orient="top", labelLimit=400, values=shown),
    )
    last = int(frame["epoch"].max())  # ty: ignore[invalid-argument-type]
    x = alt.X(
        "epoch:Q",
        title="Epoch",
        scale=alt.Scale(domain=[1, last], nice=False),
        axis=alt.Axis(format="d", tickMinStep=1),
    )
    y = alt.Y("loss:Q", title="Loss (lower is better)", scale=alt.Scale(zero=False, padding=8))
    lines = (
        alt.Chart(frame, title=RUN_TITLES[run])
        .mark_line(aria=False, strokeWidth=1.4, opacity=0.8)
        .encode(x=x, y=y, color=colour, detail=alt.Detail(["kind:N", "seed:N"]))  # ty: ignore[unresolved-attribute]
    )
    points = (
        alt.Chart(pl.DataFrame(marks))
        .mark_point(aria=False, filled=True, size=40, stroke=ocf.BLACK_1, strokeWidth=0.8)
        .encode(x=x, y=y, color=colour)  # ty: ignore[unresolved-attribute]
    )
    labels = (
        alt.Chart(pl.DataFrame(marks).unique(["epoch", "kind", "arm"]))
        .mark_text(aria=False, dx=6, dy=-6, align="left", fontSize=10, color=ocf.BLACK_1)
        .encode(x=x, y=y, text="arm:N")  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(lines, points, labels).properties(width=WIDTH_PX, height=130)


def strip_panel(*, scores: pl.DataFrame) -> charts.Panel:
    """Return the strip of each seed's headline CRPS per arm, with the mean and one SD."""

    def group(arm: str) -> str:
        if arm == paths.BENCHMARK_ARM:
            return "Benchmark (B)"
        return "Primary arm" if arm in paths.PRIMARY_ARMS else "Descriptive arm"

    order = [a for a in paths.ARMS if a in set(scores["arm"])]
    frame = scores.with_columns(group=pl.col("arm").map_elements(group, return_dtype=pl.String))
    summary = (
        frame.group_by("arm", "group")
        .agg(mean=pl.col("crps").mean(), sd=pl.col("crps").std(ddof=1))
        .with_columns(low=pl.col("mean") - pl.col("sd"), high=pl.col("mean") + pl.col("sd"))
    )
    colour = alt.Color(
        "group:N",
        scale=alt.Scale(domain=list(GROUP_COLOURS), range=list(GROUP_COLOURS.values())),
        legend=alt.Legend(title=None, orient="top"),
    )
    y = alt.Y("arm:N", title=None, sort=order)
    x_title = "Single-seed daylight CRPS (points of capacity; smaller is better)"
    dots = (
        alt.Chart(frame.select("arm", "group", "seed", "crps"))
        .mark_point(aria=False, opacity=0.55, size=22, filled=True)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X("crps:Q", title=x_title, scale=alt.Scale(zero=False)),
            y=y,
            yOffset=alt.YOffset("jitter:Q"),
            color=colour,
        )
        .transform_calculate(jitter="(datum.seed % 10) - 4.5")
    )
    bars = (
        alt.Chart(summary)
        .mark_rule(aria=False, strokeWidth=2.5, color=ocf.BLACK_1)
        .encode(x="low:Q", x2="high:Q", y=y)  # ty: ignore[unresolved-attribute]
    )
    means = (
        alt.Chart(summary)
        .mark_tick(aria=False, thickness=2.5, size=16, color=ocf.BLACK_1)
        .encode(x="mean:Q", y=y)  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(dots, bars, means).properties(width=WIDTH_PX - 40, height=26 * len(order))


def read_seed_rows(
    *, arm: paths.ArmName, seed: int, refits: list[datetime], series: int, origin: datetime
) -> pl.DataFrame:
    """Return one seed's rows of one farm and one 00 UTC run, from whichever refit forecasts it."""
    pieces = []
    for refit in refits:
        path = paths.fit_path(arm=arm, refit=refit, seed=seed)
        if path.exists():
            pieces.append(
                pl.read_parquet(path).filter(
                    (pl.col("time_series_id") == series) & (pl.col("init_time") == origin)
                )
            )
    if not pieces or sum(p.height for p in pieces) == 0:
        msg = f"arm {arm} seed {seed} has no rows of the chosen farm and run"
        raise ValueError(msg)
    return pl.concat(pieces).select(
        "time", "seed", *[pl.col(q).cast(pl.Float64) for q in common.QUANTILES]
    )


def served_trajectory(
    *, arm: paths.ArmName, seeds: list[int], refits: list[datetime], row: dict, origin: datetime
) -> pl.DataFrame:
    """Return the served forecast of one run on its whole 14-day grid, in shares of capacity.

    The seeds' quantiles are sorted within the row and averaged level by level, the mean is sorted,
    and every half-hour without a forecast (no daylight) or with the sun below the horizon at its
    middle is zero, as the export builds `solar.parquet`.
    """
    frame = pl.concat(
        [
            read_seed_rows(
                arm=arm, seed=s, refits=refits, series=row["time_series_id"], origin=origin
            )
            for s in seeds
        ]
    )
    values = np.sort(frame.select(common.QUANTILES).to_numpy(), axis=1)
    frame = frame.select("time").with_columns(
        **{q: pl.Series(values[:, i]) for i, q in enumerate(common.QUANTILES)}
    )
    mean = frame.group_by("time").agg(pl.col(common.QUANTILES).mean())
    start = origin + timedelta(hours=common.RUN_TO_ORIGIN_HOURS)
    grid = pl.DataFrame(
        {
            "time": pl.datetime_range(
                start + timedelta(minutes=30),
                start + timedelta(minutes=30 * common.HORIZON_HALF_HOURS),
                interval="30m",
                eager=True,
                time_zone="UTC",
            )
        }
    )
    full = grid.join(mean, on="time", how="left").fill_null(0.0)
    sorted_values = np.sort(full.select(common.QUANTILES).to_numpy(), axis=1)
    night = e742_export.night_mask(
        frame=full.select(
            time_series_id=pl.lit(row["time_series_id"], dtype=pl.Int64), valid_time="time"
        )
    )
    sorted_values[night] = 0.0
    return full.select(valid_time="time").with_columns(
        **{
            q: pl.Series(sorted_values[:, i] / row["effective_capacity_mw"])
            for i, q in enumerate(common.QUANTILES)
        }
    )


def observed(*, row: dict, start: datetime, end: datetime) -> pl.DataFrame:
    """Return the farm's observed power as a share of capacity between two instants."""
    return (
        scan_power()
        .filter(
            (pl.col("time_series_id") == row["time_series_id"])
            & (pl.col("time") > start)
            & (pl.col("time") <= end)
        )
        .select(
            valid_time="time",
            observed=pl.col("power").cast(pl.Float64) / row["effective_capacity_mw"],
        )
        .collect()
    )


def fan_panel(
    *,
    arm: paths.ArmName,
    seeds: list[int],
    refits: list[datetime],
    row: dict,
    origin: datetime,
    truth: pl.DataFrame,
) -> charts.Panel:
    """Return one arm's fan of the seeds' day-ahead q50 over observed power.

    Each seed's 11 quantiles are sorted within the row and set to zero where the sun is below the
    horizon at the middle of the half-hour, as `load_arm` in `e00746_score.py` does, before the
    seed's q50 is taken.
    """
    day = origin + timedelta(days=1)
    frame = pl.concat(
        [
            read_seed_rows(
                arm=arm, seed=s, refits=refits, series=row["time_series_id"], origin=origin
            )
            for s in seeds
        ]
    ).filter(
        (pl.col("time") > day + timedelta(hours=DAY_FIRST_HOUR))
        & (pl.col("time") <= day + timedelta(hours=DAY_LAST_HOUR))
    )
    values = np.sort(frame.select(common.QUANTILES).to_numpy(), axis=1)
    values[
        e742_export.night_mask(
            frame=frame.select(
                time_series_id=pl.lit(row["time_series_id"], dtype=pl.Int64), valid_time="time"
            )
        )
    ] = 0.0
    lines = frame.select(
        "seed",
        hour=e742.hours_of(column="time"),
        value=pl.Series(values[:, common.QUANTILES.index("q50")]) / row["effective_capacity_mw"],
    )
    x = e742.hour_axis(
        domain=(DAY_FIRST_HOUR, DAY_LAST_HOUR), values=[4, 8, 12, 16, 20], title=e742.MIDDLE_TITLE
    )
    y = alt.Y("value:Q", title="Share", scale=alt.Scale(domain=[0, 1], clamp=True))
    fan = (
        alt.Chart(lines)
        .mark_line(aria=False, clip=True, strokeWidth=0.8, opacity=0.5, color=ocf.BRAND_ORANGE)
        .encode(x=x, y=y, detail="seed:N")  # ty: ignore[unresolved-attribute]
    )
    actual = (
        alt.Chart(truth)
        .mark_line(aria=False, clip=True, strokeWidth=1.6, color=ocf.BLACK_1)
        .encode(x=x, y=y)  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(fan, actual).properties(
        width=WIDTH_PX, height=FAN_HEIGHT_PX, title=paths.ARM_TITLES[arm]
    )


def example_panel(
    *, served: dict[paths.ArmName, pl.DataFrame], truth: pl.DataFrame, x: alt.X, title: str
) -> charts.Panel:
    """Return a panel of the served arms' q50 lines and q05-q95 bands over observed power."""
    names = list(served)
    domain = [*names, "Observed"]
    colours = alt.Scale(domain=domain, range=[*(EXAMPLE_COLOURS[a] for a in names), ocf.BLACK_1])
    y = alt.Y("value:Q", title="Share of capacity", scale=alt.Scale(domain=[0, 1], clamp=True))
    bands = [
        alt.Chart(frame.select("x", "q05", "q95"))
        .mark_area(aria=False, clip=True, opacity=0.25, color=EXAMPLE_BANDS[name])
        .encode(x=x, y=alt.Y("q05:Q", scale=alt.Scale(domain=[0, 1], clamp=True)), y2="q95:Q")  # ty: ignore[unresolved-attribute]
        for name, frame in served.items()
    ]
    lines = pl.concat(
        [frame.select("x", value="q50", arm=pl.lit(name)) for name, frame in served.items()]
        + [truth.select("x", value="observed", arm=pl.lit("Observed"))]
    )
    line = (
        alt.Chart(lines)
        .mark_line(aria=False, clip=True, strokeWidth=1.4)
        .encode(  # ty: ignore[unresolved-attribute]
            x=x,
            y=y,
            color=alt.Color("arm:N", scale=colours, legend=alt.Legend(title=None, orient="top")),
            detail="arm:N",
        )
    )
    return alt.layer(*bands, line).properties(width=WIDTH_PX, height=170, title=title)


def main() -> None:
    """Draw and save the five charts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--refit", type=str, default="2026-02-01", help="The loss chart's refit.")
    parser.add_argument("--refits", nargs="+", default=[f"{r:%Y-%m-%d}" for r in paths.REFITS])
    parser.add_argument("--loss-seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(paths.SERVED_SEEDS))
    parser.add_argument("--label", type=str, default="A", help="The private label of the farm.")
    parser.add_argument("--site", type=str, default=None, help="The farm by site code instead.")
    parser.add_argument(
        "--day", type=str, default="2026-04-15", help="The day-ahead day (origin the day before)."
    )
    parser.add_argument("--out-dir", type=Path, default=paths.DOCS_CHART_DIR)
    args = parser.parse_args()
    refits = [datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits]
    sites = pv_sites()
    labels = paths.farm_labels()
    if args.site is not None:
        row = sites.filter(pl.col("site") == args.site).row(0, named=True)
    else:
        by_label = {letter: series for series, letter in labels.items()}
        row = sites.filter(pl.col("time_series_id") == by_label[args.label]).row(0, named=True)
    farm = f"Solar {labels[row['time_series_id']]}"
    day = date.fromisoformat(args.day)
    origin = datetime(day.year, day.month, day.day, tzinfo=UTC) - timedelta(days=1)

    save(
        chart=charts.figure(
            panels=[
                loss_panel(run=run, refit=args.refit, seeds=args.loss_seeds) for run in paths.RUNS
            ],
            number=1,
            title="Training and stopping-window losses of each training run",
            subtitle=[
                (
                    "Negative log-likelihood of the network's forecast distribution per epoch, "
                    f"for one refit of the three and seeds {', '.join(map(str, args.loss_seeds))} "
                    "(one line per seed). The stopping window is the last 61 days before the "
                    "refit, held out of training. Labelled dots: the epoch each arm keeps, on the "
                    "loss curve that chose it."
                ),
            ],
            figure_planning=None,
        ),
        name="losses",
        out_dir=args.out_dir,
    )

    scores = pl.read_csv(paths.SCORE_DIR / "seed_scores.csv")
    save(
        chart=charts.figure(
            panels=[strip_panel(scores=scores)],
            number=2,
            title="Each seed's daylight CRPS, by training setting",
            subtitle=[
                (
                    "Daylight CRPS of each single-seed forecast over the six solar farms, "
                    "November to June of the backtest year, in points of capacity. Dot: one seed. "
                    "Black bar: the mean minus to the mean plus one standard deviation across "
                    "seeds; tick: the mean."
                ),
            ],
            figure_planning=None,
        ),
        name="seed_crps",
        out_dir=args.out_dir,
    )

    day_start = datetime(day.year, day.month, day.day, tzinfo=UTC)
    truth_day = observed(
        row=row,
        start=day_start + timedelta(hours=DAY_FIRST_HOUR),
        end=day_start + timedelta(hours=DAY_LAST_HOUR),
    ).select(hour=e742.hours_of(), value="observed")
    save(
        chart=charts.figure(
            panels=[
                fan_panel(
                    arm=arm,
                    seeds=args.seeds,
                    refits=refits,
                    row=row,
                    origin=origin,
                    truth=truth_day,
                )
                for arm in paths.ARMS
            ],
            number=3,
            title="How far the seeds' day-ahead medians spread, by training setting",
            subtitle=[
                (
                    f"{farm}, one spring day of the backtest year, forecast at 12:00 UTC the day "
                    f"before. Orange: q50 of each of {len(args.seeds)} seeds. Black: observed "
                    "power. Share of capacity; daylight hours only, each half-hour at its middle."
                ),
            ],
            figure_planning=None,
        ),
        name="q50_fan",
        out_dir=args.out_dir,
    )

    start = origin + timedelta(hours=common.RUN_TO_ORIGIN_HOURS)
    served = {
        arm: served_trajectory(arm=arm, seeds=args.seeds, refits=refits, row=row, origin=origin)
        for arm in EXAMPLE_ARMS
    }
    truth = observed(
        row=row, start=start, end=start + timedelta(minutes=30 * common.HORIZON_HALF_HOURS)
    )
    day_ahead = {
        arm: frame.filter(
            (pl.col("valid_time") > day_start + timedelta(hours=DAY_FIRST_HOUR))
            & (pl.col("valid_time") <= day_start + timedelta(hours=DAY_LAST_HOUR))
        ).with_columns(x=e742.hours_of())
        for arm, frame in served.items()
    }
    hour_x = alt.X(
        "x:Q",
        title=e742.MIDDLE_TITLE,
        scale=alt.Scale(domain=[DAY_FIRST_HOUR, DAY_LAST_HOUR], nice=False),
        axis=alt.Axis(values=[4, 8, 12, 16, 20], format="d"),
    )
    save(
        chart=charts.figure(
            panels=[
                example_panel(
                    served=day_ahead,
                    truth=truth_day.rename({"hour": "x", "value": "observed"}),
                    x=hour_x,
                    title="Day-ahead",
                )
            ],
            number=4,
            title="Day-ahead forecast of the twenty-seed served forecast, four arms",
            subtitle=[
                (
                    f"{farm}, one spring day of the backtest year, forecast at 12:00 UTC the day "
                    f"before. Line: q50 of the mean of {len(args.seeds)} seeds. Shade: q05 to q95. "
                    "Black: observed power. Share of capacity; daylight hours only."
                ),
            ],
            figure_planning=None,
        ),
        name="day_ahead_example",
        out_dir=args.out_dir,
    )
    days = (pl.col("valid_time") - pl.lit(start)).dt.total_minutes() / 1440.0 - 1.0 / 96.0
    long_x = alt.X(
        "x:Q",
        title="Days after the forecast origin",
        scale=alt.Scale(domain=[0, 14], nice=False),
        axis=alt.Axis(values=list(range(0, 15, 2)), format="d"),
    )
    save(
        chart=charts.figure(
            panels=[
                example_panel(
                    served={arm: f.with_columns(x=days) for arm, f in served.items()},
                    truth=truth.with_columns(x=days),
                    x=long_x,
                    title="Fourteen days",
                )
            ],
            number=5,
            title="The same forecast over its whole 14-day horizon",
            subtitle=[
                (
                    f"{farm}, the forecast made at 12:00 UTC the day before the day of figure 4. "
                    f"Line: q50 of the mean of {len(args.seeds)} seeds. Shade: q05 to "
                    "q95. Black: observed power. Share of capacity."
                ),
            ],
            figure_planning=None,
        ),
        name="fourteen_day_example",
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        fit.record_failure(label="charts", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)
