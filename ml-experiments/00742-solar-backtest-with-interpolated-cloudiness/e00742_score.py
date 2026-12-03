"""Score each arm's `solar.parquet` against experiment 666's, and print the report.

Every file is read as stored (experiment 666's is not refitted). The truth, the capacity, and the
loss are experiment 666's (`e00666_score.py`): observed power is the cleaned power over the
stored effective capacity, scores are in points of capacity, and the CRPS is the mean pinball loss
over the 11 levels times 100. Rows are daylight half-hours (experiment 666's flag, stored in the
inputs, so every file is scored on the same rows). Headline rows have a valid time before
2026-07-01; rows from origin months 2026-07 to 2026-10 are descriptive.

The arms are `I` (interpolated shortwave, the headline arm), `IX` (interpolated shortwave and
extras, the secondary arm), and `P` (experiment 666's inputs refitted, the placebo). The reference
is experiment 666's stored file unless `--reference` names another file (a smoke test passes arm
P's file, because experiment 666's file holds no origin before 2025-11-01).

Every interval resamples whole 14-day blocks of origins: block = floor((origin date - 2025-11-01)
/ 14 days), passed as the `month` grouping of `studies.bootstrap`. Resampling single origins and
calendar months are sensitivity rows, outside the Bonferroni family.

The report holds, in order:

1. The window-edge statistic of q50. For each series and forecast, the absolute change of q50
   from the previous half-hour, divided by the farm's stored effective capacity (the unit of the
   scores), at leads up to 144 h (3-hour windows). The edge excess at the half-hour ending E
   (09:30, 12:30, and 15:30 UTC) is its value there minus the mean of its values at the
   half-hours ending 30 minutes before and 30 minutes after E, per series, forecast, and day,
   averaged over the three E. The same statistic is computed on observed power (the cleaned
   power of `studies.power.scan_power`, which the scores also use). Each arm's fall
   from the reference, and a 95% interval of the paired arm-minus-reference excess.
2. The same edge statistic on the inputs `ghi_mean`, `pl_mean`, and the four extras, for
   experiment 666's inputs and arms I and IX, in units of the input's daylight standard deviation
   in experiment 666's inputs at each farm.
3. The paired change in daylight CRPS and in the normalised MAE of the median (arm minus
   reference): overall, by lead band (days 1, 2-3, 4-7, 8-14 from the 12:00 UTC origin), and by
   position inside the native window (ends: the first and last half-hour of a window, the pair
   straddling each edge; shoulders: the second and second-last; middle: the rest), plus the ends
   minus middle difference of the change, the headline test of where the effect lies. Intervals
   are Bonferroni-corrected over the 36 contrasts of arms I and IX; arm P's are at the same level
   as a control.
4. Each seed's CRPS on the headline rows for every arm and for the reference, from the per-seed fit
   files, beside the placebo rule: if |P - reference| is at least half of |I - reference| in
   daylight CRPS, arm I's skill change is not separable from training noise (likewise for IX).
5. The deliverable rule: whichever of I and IX passes both the 75% edge-excess rule and the +0.05
   guard, with the larger fall in edge excess.
6. Per lead band, each file's CRPS, normalised MAE, q05-q95 coverage, and shares above q99 and
   below q01, the climatology's CRPS, and each file's skill score against the climatology.
7. The same scores by origin month for the descriptive months.

Run the script with these commands:

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-* \
        <python> e00742_score.py [--arms I IX P] [--resamples N] [--workers 8]
"""

import argparse
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final, Literal

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00666_score as old
import e00666_solar_fit as solar_fit
import e00742_common as paths
import e00742_export as export
import numpy as np
import polars as pl
from studies.power import scan_power
from studies.pv_dataset import pv_sites

from studies import bootstrap

type MetricType = Literal["score", "mae_median"]
type BlockType = Literal["14-day block", "origin", "calendar month"]

HEADLINE_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
BLOCK_START: Final[date] = date(2025, 11, 1)
BLOCK_DAYS: Final[int] = 14
FAMILY_ARMS: Final[tuple[paths.ArmType, ...]] = ("I", "IX")
METRICS: Final[tuple[MetricType, ...]] = ("score", "mae_median")
BAND_LABELS: Final[tuple[str, ...]] = ("1 d", "2-3 d", "4-7 d", "8-14 d")
POSITIONS: Final[tuple[str, ...]] = ("ends", "shoulders", "middle")
SCOPE_NAMES: Final[tuple[str, ...]] = (
    "all rows",
    *(f"lead {b}" for b in BAND_LABELS),
    *(f"window {p}" for p in POSITIONS),
)
N_CONTRASTS: Final[int] = len(FAMILY_ARMS) * (len(METRICS) * len(SCOPE_NAMES) + len(METRICS))
"""Arms I and IX, each with two metrics times eight scopes plus two ends-minus-middle tests."""
LEVEL: Final[float] = 100.0 * (1.0 - 0.05 / N_CONTRASTS)
"""The Bonferroni-corrected coverage in percent of each interval of the contrasts."""
THREE_HOUR_UNTIL_MINUTES: Final[int] = common.THREE_HOURLY_UNTIL_HOURS * 60
EDGE_ENDS: Final[tuple[int, ...]] = (570, 750, 930)
"""The half-hours ending 09:30, 12:30, and 15:30 UTC, as minutes after midnight."""
KEYS: Final[list[str]] = ["time_series_id", "valid_time", "nwp_init_time"]
INPUT_COLUMNS: Final[tuple[str, ...]] = (
    "ghi_mean",
    "pl_mean",
    "relative_humidity",
    "longwave",
    "precipitation",
    "pressure_surface",
)
EDGE_RULE_FALL_PCT: Final[float] = 75.0
GUARD_POINTS: Final[float] = 0.05
PLACEBO_SHARE: Final[float] = 0.5
RATIO_SEED: Final[int] = 742
"""The seed of the ends-minus-middle block bootstrap's random draws."""


def minute_of_day() -> pl.Expr:
    """Return the valid time's minutes after 00:00 UTC (the hour is Int8, so widen it first)."""
    return pl.col("valid_time").dt.hour().cast(pl.Int32) * 60 + pl.col("valid_time").dt.minute()


def lead_band(*, days: pl.Expr) -> pl.Expr:
    """Return the lead band of a lead in days from the 12:00 UTC origin."""
    return (
        pl.when(days < 1)
        .then(pl.lit(BAND_LABELS[0]))
        .when(days < 3)
        .then(pl.lit(BAND_LABELS[1]))
        .when(days < 7)
        .then(pl.lit(BAND_LABELS[2]))
        .otherwise(pl.lit(BAND_LABELS[3]))
    )


def window_position(*, valid: pl.Expr, init: pl.Expr) -> pl.Expr:
    """Return the half-hour's position inside its native window: ends, shoulders, or middle.

    The windows of the 00 UTC run are 3 hours wide to lead 144 h and 6 hours wide after. The
    ends are the first and last half-hour of a window, the shoulders the second and second-last.
    """
    lead = (valid - init).dt.total_minutes()
    width = pl.when(lead <= THREE_HOUR_UNTIL_MINUTES).then(180).otherwise(360)
    k = ((lead - 30) % width) // 30
    last = width // 30 - 1
    return (
        pl.when((k == 0) | (k == last))
        .then(pl.lit("ends"))
        .when((k == 1) | (k == last - 1))
        .then(pl.lit("shoulders"))
        .otherwise(pl.lit("middle"))
    )


def block_of(*, kind: BlockType) -> pl.Expr:
    """Return each row's resampling block label, from its 00 UTC run `nwp_init_time`."""
    origin = pl.col("nwp_init_time").dt.date()
    if kind == "14-day block":
        days = (origin - pl.lit(BLOCK_START)).dt.total_days()
        return (days // BLOCK_DAYS).cast(pl.String)
    if kind == "origin":
        return origin.cast(pl.String)
    return origin.dt.strftime("%Y-%m")


def edge_changes(*, frame: pl.DataFrame, by: list[str], capacity: pl.DataFrame) -> pl.DataFrame:
    """Return `frame` with `change`: the absolute change of `value` over the previous half-hour.

    Args:
        frame: Rows with `time_series_id`, `valid_time`, `value`, and the columns in `by`.
        by: The columns that separate one trajectory (a forecast, or the observed series).
        capacity: One row per `time_series_id` with `scale`, the quantity that divides each change
            (the farm's stored effective capacity in MW for power, the input's standard deviation
            for an input).

    Returns:
        The rows with `change` in units of `scale`, null where the previous half-hour of the
        trajectory is missing.
    """
    ordered = frame.sort(*by, "valid_time")
    return (
        ordered.with_columns(
            gap=(pl.col("valid_time") - pl.col("valid_time").shift().over(by)).dt.total_minutes(),
            step=(pl.col("value") - pl.col("value").shift().over(by)).abs(),
        )
        .join(capacity, on="time_series_id")
        .with_columns(change=pl.when(pl.col("gap") == 30).then(pl.col("step") / pl.col("scale")))
    )


def edge_excess(*, changes: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Return one excess per trajectory and day and edge: the edge change minus its neighbours'."""
    minute = minute_of_day()
    pieces = [
        pl.DataFrame(
            schema={
                **{c: changes.schema[c] for c in by},
                "day": pl.Date,
                "edge_end": pl.Int32,
                "excess": pl.Float64,
                "edge": pl.Float64,
                "neighbours": pl.Float64,
            }
        )
    ]
    for end in EDGE_ENDS:
        wanted = changes.filter(minute.is_in([end - 30, end, end + 30])).with_columns(
            slot=pl.when(minute == end)
            .then(pl.lit("edge"))
            .when(minute == end - 30)
            .then(pl.lit("before"))
            .otherwise(pl.lit("after")),
            day=pl.col("valid_time").dt.date(),
        )
        wide = wanted.pivot(on="slot", index=[*by, "day"], values="change")
        if not {"edge", "before", "after"} <= set(wide.columns):
            continue
        pieces.append(
            wide.drop_nulls(["edge", "before", "after"]).select(
                *by,
                "day",
                edge_end=pl.lit(end, dtype=pl.Int32),
                excess=pl.col("edge") - (pl.col("before") + pl.col("after")) / 2,
                edge="edge",
                neighbours=(pl.col("before") + pl.col("after")) / 2,
            )
        )
    return pl.concat(pieces)


def summarise_excess(*, excess: pl.DataFrame) -> dict[str, float]:
    """Return the mean excess (in percent of the scale) overall and at each edge."""
    per_edge = excess.group_by("edge_end").agg(
        excess=pl.col("excess").mean(),
        edge=pl.col("edge").mean(),
        neighbours=pl.col("neighbours").mean(),
    )
    return {
        "edge_excess_pct": 100 * float(per_edge["excess"].to_numpy().mean()),
        "edge_pct": 100 * float(per_edge["edge"].to_numpy().mean()),
        "neighbours_pct": 100 * float(per_edge["neighbours"].to_numpy().mean()),
        **{
            f"excess_{e // 60:02d}:{e % 60:02d}": 100
            * float(per_edge.filter(pl.col("edge_end") == e)["excess"].item())
            for e in EDGE_ENDS
            if per_edge.filter(pl.col("edge_end") == e).height
        },
    }


def capacity_frame() -> pl.DataFrame:
    """Return each farm's stored effective capacity (MW) as `scale`."""
    return pv_sites().select(
        pl.col("time_series_id").cast(pl.Int8),
        scale=pl.col("effective_capacity_mw").cast(pl.Float64),
    )


def edge_report(*, forecasts: dict[str, pl.DataFrame]) -> dict[str, float]:
    """Print the half-hour profile and the edge excess of each forecast and of observed power.

    Args:
        forecasts: Each source's forecast file (the reference and the arms), keyed by name.

    Returns:
        Each source's mean edge excess, in percent of capacity.
    """
    capacity = capacity_frame()
    first = next(iter(forecasts.values()))
    truth = (
        scan_power()
        .filter(
            pl.col("time_series_id").is_in(
                first["time_series_id"].unique().cast(pl.Int32).to_list()
            )
            & (pl.col("time") < HEADLINE_END)
            & (pl.col("time") <= first["valid_time"].max())
            & (pl.col("time") >= first["valid_time"].min())
        )
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            valid_time="time",
            value=pl.col("power").cast(pl.Float64),
        )
        # Observed power counts where it is finite, as in the scoring truth.
        .filter(pl.col("value").is_finite())
        .collect()
        .with_columns(trajectory=pl.lit(0))
    )
    results: dict[str, pl.DataFrame] = {
        "observed": edge_changes(
            frame=truth, by=["trajectory", "time_series_id"], capacity=capacity
        )
    }
    for arm, frame in forecasts.items():
        scoped = frame.filter(
            (pl.col("valid_time") < HEADLINE_END)
            & (
                (pl.col("valid_time") - pl.col("nwp_init_time")).dt.total_minutes()
                <= THREE_HOUR_UNTIL_MINUTES
            )
        ).select(
            "time_series_id", "nwp_init_time", "valid_time", value=pl.col("q50").cast(pl.Float64)
        )
        results[arm] = edge_changes(
            frame=scoped, by=["time_series_id", "nwp_init_time"], capacity=capacity
        )

    minute = minute_of_day()
    profile = pl.concat(
        [
            frame.filter(minute.is_between(8 * 60 + 30, 16 * 60 + 30))
            .group_by(hhmm=minute)
            .agg(mean_change=pl.col("change").mean())
            .with_columns(source=pl.lit(arm))
            for arm, frame in results.items()
        ]
    )
    wide = profile.pivot(on="source", index="hhmm", values="mean_change").sort("hhmm")
    print("\nMean |half-hour change in q50| in percent of the farm's capacity, leads to 144 h")
    print("(observed power: all days). Rows are the half-hour's end, minutes after 00:00 UTC.")
    print(wide.with_columns(pl.exclude("hhmm") * 100).select("hhmm", pl.exclude("hhmm").round(2)))

    excess = {
        arm: edge_excess(
            changes=frame,
            by=["trajectory", "time_series_id"]
            if arm == "observed"
            else ["time_series_id", "nwp_init_time"],
        )
        for arm, frame in results.items()
    }
    table = pl.DataFrame(
        [{"source": arm, **summarise_excess(excess=frame)} for arm, frame in excess.items()],
        infer_schema_length=None,
    )
    print("\nWindow-edge excess (percentage points of capacity), mean of 09:30, 12:30, 15:30")
    print(table.with_columns(pl.exclude("source").round(3)))
    means = dict(zip(table["source"], table["edge_excess_pct"], strict=True))
    reference = "reference"
    for arm in (a for a in forecasts if a != reference):
        fall = 100 * (1 - means[arm] / means[reference])
        paired = (
            excess[arm]
            .join(
                excess[reference],
                on=["time_series_id", "nwp_init_time", "day", "edge_end"],
                suffix="_ref",
            )
            .with_columns(
                difference=pl.col("excess") - pl.col("excess_ref"),
                block=block_of(kind="14-day block"),
            )
        )
        interval = bootstrap.bootstrap_row_difference(
            values=paired["difference"].to_numpy(), months=paired["block"].to_numpy()
        )
        print(
            f"arm {arm}: fall in the edge excess from the reference {fall:.1f}%; paired change "
            f"{100 * interval['difference']:.3f} [{100 * interval['lower_95']:.3f}, "
            f"{100 * interval['upper_95']:.3f}] points of capacity (95%, 14-day blocks, "
            f"{interval['n_months']} blocks, {interval['n_rows']:,} cases)",
            flush=True,
        )
        means[f"fall_{arm}"] = fall
    table.write_csv(paths.SCORE_DIR / "edge_excess.csv")
    wide.write_csv(paths.SCORE_DIR / "edge_profile.csv")
    return means


def input_edge_report(*, runs: list[datetime], sites: list[int]) -> None:
    """Print the edge excess of six inputs, for experiment 666's inputs and arms I and IX.

    Each input's change is divided by the input's standard deviation over the scoped daylight
    half-hours of experiment 666's inputs at the same farm, so every source shares one scale.
    """
    sources: dict[str, Path] = {"e666": common.SOLAR_DIR}
    sources.update({arm: paths.inputs_dir(arm=arm) for arm in paths.BUILT_ARMS})
    names = pv_sites().filter(pl.col("time_series_id").is_in(sites))["site"].to_list()
    frames = {}
    for source, folder in sources.items():
        files = [folder / f"{s}.parquet" for s in names if (folder / f"{s}.parquet").exists()]
        if len(files) != len(names):
            print(f"input edge statistic: {source} lacks some farms' inputs, left out", flush=True)
            continue
        frames[source] = (
            pl.scan_parquet(files)
            .filter(
                pl.col("daylight")
                & pl.col("init_time").is_in(runs)
                & (pl.col("time") < HEADLINE_END)
                & (pl.col("lead_hours") <= common.THREE_HOURLY_UNTIL_HOURS)
            )
            .select(
                pl.col("time_series_id").cast(pl.Int8),
                pl.col("init_time").alias("nwp_init_time"),
                pl.col("time").alias("valid_time"),
                *[pl.col(c).cast(pl.Float64) for c in INPUT_COLUMNS],
            )
            .collect()
        )
    if "e666" not in frames:
        return
    rows = []
    for column in INPUT_COLUMNS:
        scale = frames["e666"].group_by("time_series_id").agg(scale=pl.col(column).std())
        row: dict[str, object] = {"input": column}
        for source, frame in frames.items():
            changes = edge_changes(
                frame=frame.select(
                    "time_series_id", "nwp_init_time", "valid_time", value=pl.col(column)
                ),
                by=["time_series_id", "nwp_init_time"],
                capacity=scale,
            )
            excess = edge_excess(changes=changes, by=["time_series_id", "nwp_init_time"])
            summary = summarise_excess(excess=excess)
            row[f"excess_{source}"] = summary["edge_excess_pct"]
            row[f"neighbours_{source}"] = summary["neighbours_pct"]
        rows.append(row)
    table = pl.DataFrame(rows)
    print("\nInput window-edge excess (percent of the input's daylight SD in experiment 666)")
    print(table.with_columns(pl.exclude("input").round(2)))
    table.write_csv(paths.SCORE_DIR / "input_edge_excess.csv")


def climatology(
    *, sites: pl.DataFrame, forecast: pl.DataFrame, refits: list[datetime]
) -> pl.DataFrame:
    """Return the rows with quantiles of earlier power at the same month and half-hour.

    Copied from `e00666_score.climatology`, with the refit dates as an argument so that a smoke
    test can score origins before the backtest year.
    """
    ids = sites["time_series_id"].to_list()
    power = (
        scan_power()
        .filter(pl.col("time_series_id").is_in(ids))
        .select("time_series_id", "time", "power")
        .collect()
        .join(sites.select("time_series_id", "effective_capacity_mw"), on="time_series_id")
        .with_columns(
            pl.col("time_series_id").cast(pl.Int8),
            fraction=pl.col("power") / pl.col("effective_capacity_mw"),
        )
    )
    capacity = sites.select(pl.col("time_series_id").cast(pl.Int8), "effective_capacity_mw")
    pieces = []
    for refit in refits:
        end = solar_fit.month_add(start=refit, months=solar_fit.REFIT_MONTHS)
        history = (
            power.filter(pl.col("time") < refit)
            .with_columns(
                month_of_year=pl.col("time").dt.month(),
                half_hour=pl.col("time").dt.hour() * 2 + pl.col("time").dt.minute() // 30,
            )
            .group_by("time_series_id", "month_of_year", "half_hour")
            .agg(
                **{
                    q: pl.col("fraction").quantile(level)
                    for q, level in zip(common.QUANTILES, common.LEVELS, strict=True)
                }
            )
        )
        rows = forecast.filter(
            (pl.col("nwp_init_time") >= refit) & (pl.col("nwp_init_time") < end)
        ).with_columns(
            month_of_year=pl.col("valid_time").dt.month(),
            half_hour=pl.col("valid_time").dt.hour() * 2 + pl.col("valid_time").dt.minute() // 30,
        )
        rows = (
            rows.drop(list(common.QUANTILES))
            .join(history, on=["time_series_id", "month_of_year", "half_hour"], how="left")
            .join(capacity, on="time_series_id")
            .with_columns(pl.col(common.QUANTILES) * pl.col("effective_capacity_mw"))
        )
        pieces.append(rows.drop("month_of_year", "half_hour", "effective_capacity_mw"))
    return pl.concat(pieces)


def per_row_losses(*, frame: pl.DataFrame, suffix: str) -> pl.DataFrame:
    """Return the per-row score columns of the quantiles named `q01<suffix>` and so on.

    The pinball loss and the other columns are those of `e00666_score.losses`, in points of
    capacity.
    """
    y = frame["actual"].to_numpy().astype(np.float64)
    q = np.stack(
        [
            frame[name + suffix].to_numpy().astype(np.float64) / frame["capacity_mw"].to_numpy()
            for name in common.QUANTILES
        ],
        axis=1,
    )
    d = y[:, None] - q
    levels = old.LEVELS
    return pl.DataFrame(
        {
            f"score{suffix}": 100 * np.maximum(levels * d, (levels - 1) * d).mean(axis=1),
            f"mae_median{suffix}": 100 * np.abs(d[:, 5]),
            f"inside{suffix}": ((y >= q[:, 1]) & (y <= q[:, 9])).astype(float),
            f"above{suffix}": (y > q[:, 10]).astype(float),
            f"below{suffix}": (y < q[:, 0]).astype(float),
        }
    )


def scored_rows(
    *,
    reference: pl.DataFrame,
    arms: dict[str, pl.DataFrame],
    flags: pl.DataFrame,
    refits: list[datetime],
) -> pl.DataFrame:
    """Return the daylight rows that the reference, the arms, and climatology cover, with losses."""
    sites = pv_sites()
    daylight = flags.filter(pl.col("daylight")).select(KEYS)
    base = old.prepare(
        forecast=reference.join(daylight, on=KEYS, how="semi"), sites=sites, mask=False
    ).rename({q: f"{q}_ref" for q in common.QUANTILES})
    clim = climatology(
        sites=sites, forecast=reference.join(daylight, on=KEYS, how="semi"), refits=refits
    )
    others = {**arms, "clim": clim}
    for name, frame in others.items():
        base = base.join(
            frame.select(*KEYS, **{f"{q}_{name}": pl.col(q) for q in common.QUANTILES}),
            on=KEYS,
            how="inner",
            validate="1:1",
        )
    base = base.drop_nulls([f"{q}_clim" for q in common.QUANTILES])
    losses = pl.concat(
        [per_row_losses(frame=base, suffix=f"_{s}") for s in ("ref", *arms, "clim")],
        how="horizontal",
    )
    return base.select(
        *KEYS,
        "power_fcst_init_time",
        "month",
        "actual",
        "capacity_mw",
        band=lead_band(days=pl.col("days")),
        position=window_position(valid=pl.col("valid_time"), init=pl.col("nwp_init_time")),
        headline=pl.col("valid_time") < HEADLINE_END,
        **{kind: block_of(kind=kind) for kind in ("14-day block", "origin", "calendar month")},
    ).hstack(losses)


def scope_condition(*, scope: str) -> pl.Expr:
    """Return the row filter of one named scope of the contrasts."""
    if scope == "all rows":
        return pl.lit(value=True)
    if scope.startswith("lead "):
        return pl.col("band") == scope.removeprefix("lead ")
    return pl.col("position") == scope.removeprefix("window ")


@dataclass(frozen=True)
class IntervalTask:
    """One interval to compute in a worker process.

    A `paired` task carries the per-row losses of the arm and the reference; a `ratio` task (the
    ends-minus-middle test) carries the per-row paired change, the position masks, and the blocks.
    """

    kind: Literal["paired", "ratio"]
    arm: str
    metric: MetricType
    scope: str
    blocks_kind: BlockType
    rows: int
    change: float
    level: float
    resamples: int
    losses: pl.DataFrame | None = None
    difference: np.ndarray | None = None
    is_ends: np.ndarray | None = None
    is_middle: np.ndarray | None = None
    blocks: np.ndarray | None = None


def mean_of(values: pl.Series) -> float:
    """Return the mean of a numeric series as a float (NaN when empty)."""
    return float(values.to_numpy().astype(np.float64).mean()) if len(values) else float("nan")


def ratio_difference_bounds(*, task: IntervalTask) -> tuple[float, float]:
    """Bound the ends-minus-middle difference of the mean paired change, resampling whole blocks.

    Each resample draws the blocks with replacement and recomputes the mean change at the window
    ends and at the window middles from the drawn blocks' sums and counts.
    """
    assert task.blocks is not None
    assert task.difference is not None
    assert task.is_ends is not None
    assert task.is_middle is not None
    unique, index = np.unique(task.blocks, return_inverse=True)
    sums = np.zeros((2, len(unique)))
    counts = np.zeros((2, len(unique)))
    for row, mask in enumerate((task.is_ends, task.is_middle)):
        np.add.at(sums[row], index[mask], task.difference[mask])
        np.add.at(counts[row], index[mask], 1.0)
    generator = np.random.default_rng(RATIO_SEED)
    drawn = generator.integers(0, len(unique), size=(task.resamples, len(unique)))
    ends = sums[0][drawn].sum(axis=1) / counts[0][drawn].sum(axis=1)
    middle = sums[1][drawn].sum(axis=1) / counts[1][drawn].sum(axis=1)
    tail = (100.0 - task.level) / 2.0
    values = ends - middle
    return float(np.nanpercentile(values, tail)), float(np.nanpercentile(values, 100.0 - tail))


def interval_task(task: IntervalTask) -> dict[str, object]:
    """Return one contrast's interval; run in a worker process."""
    if task.kind == "paired":
        assert task.losses is not None
        lower, upper = bootstrap.bootstrap_difference_at_level(
            losses=task.losses,
            treatment="arm",
            reference="reference",
            metric=task.metric,
            level=task.level,
            n_resamples=task.resamples,
        )
    else:
        lower, upper = ratio_difference_bounds(task=task)
    return {
        "arm": task.arm,
        "metric": task.metric,
        "scope": task.scope,
        "blocks_kind": task.blocks_kind,
        "rows": task.rows,
        "change": task.change,
        "lower": lower,
        "upper": upper,
    }


def paired_task(
    *,
    headline: pl.DataFrame,
    arm: str,
    metric: MetricType,
    scope: str,
    blocks_kind: BlockType,
    resamples: int,
) -> IntervalTask:
    """Return the task of one paired contrast (arm minus reference) on one scope."""
    selected = headline.filter(scope_condition(scope=scope))
    losses = pl.concat(
        [
            selected.select(
                arm=pl.lit(name),
                site=pl.col("time_series_id").cast(pl.String),
                time="row_id",
                seed=pl.lit(0),
                month=blocks_kind,
                **{metric: pl.col(f"{metric}_{suffix}")},
            )
            for name, suffix in (("arm", arm), ("reference", "ref"))
        ]
    )
    return IntervalTask(
        kind="paired",
        arm=arm,
        metric=metric,
        scope=scope,
        blocks_kind=blocks_kind,
        rows=selected.height,
        change=mean_of(selected[f"{metric}_{arm}"] - selected[f"{metric}_ref"]),
        level=LEVEL,
        resamples=resamples,
        losses=losses,
    )


def ratio_task(
    *,
    headline: pl.DataFrame,
    arm: str,
    metric: MetricType,
    blocks_kind: BlockType,
    resamples: int,
) -> IntervalTask:
    """Return the task of the ends-minus-middle difference of one arm's paired change."""
    difference = (headline[f"{metric}_{arm}"] - headline[f"{metric}_ref"]).to_numpy()
    is_ends = (headline["position"] == "ends").to_numpy()
    is_middle = (headline["position"] == "middle").to_numpy()
    return IntervalTask(
        kind="ratio",
        arm=arm,
        metric=metric,
        scope="ends minus middle",
        blocks_kind=blocks_kind,
        rows=int(is_ends.sum() + is_middle.sum()),
        change=float(difference[is_ends].mean() - difference[is_middle].mean()),
        level=LEVEL,
        resamples=resamples,
        difference=difference,
        is_ends=is_ends,
        is_middle=is_middle,
        blocks=headline[blocks_kind].to_numpy(),
    )


def contrast_tasks(
    *, headline: pl.DataFrame, arms: list[str], resamples: int
) -> list[IntervalTask]:
    """Return every interval to compute: the family, arm P's control rows, and the sensitivity rows.

    With 14-day blocks, each arm gets both metrics on every scope and both ends-minus-middle
    tests. Resampling single origins and calendar months is a sensitivity check of the overall
    CRPS change and of its ends-minus-middle difference only.
    """
    tasks: list[IntervalTask] = []
    sensitivity_blocks: tuple[BlockType, ...] = ("origin", "calendar month")
    for arm in arms:
        for metric in METRICS:
            tasks.extend(
                paired_task(
                    headline=headline,
                    arm=arm,
                    metric=metric,
                    scope=scope,
                    blocks_kind="14-day block",
                    resamples=resamples,
                )
                for scope in SCOPE_NAMES
            )
            tasks.append(
                ratio_task(
                    headline=headline,
                    arm=arm,
                    metric=metric,
                    blocks_kind="14-day block",
                    resamples=resamples,
                )
            )
        for blocks_kind in sensitivity_blocks:
            tasks.append(
                paired_task(
                    headline=headline,
                    arm=arm,
                    metric="score",
                    scope="all rows",
                    blocks_kind=blocks_kind,
                    resamples=resamples,
                )
            )
            tasks.append(
                ratio_task(
                    headline=headline,
                    arm=arm,
                    metric="score",
                    blocks_kind=blocks_kind,
                    resamples=resamples,
                )
            )
    return tasks


def contrasts(*, rows: pl.DataFrame, arms: list[str], resamples: int, workers: int) -> pl.DataFrame:
    """Print and return the paired changes (arm minus reference) with their intervals."""
    # `row_id` identifies a row within a site: the valid time and the lead together.
    headline = rows.filter(pl.col("headline")).with_columns(
        row_id=pl.col("valid_time").dt.epoch("s") * 1_000_000
        + (pl.col("valid_time") - pl.col("nwp_init_time")).dt.total_minutes(),
    )
    tasks = contrast_tasks(headline=headline, arms=arms, resamples=resamples)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        out = list(pool.map(interval_task, tasks))
    table = pl.DataFrame(out).with_columns(
        family=pl.col("arm").is_in(FAMILY_ARMS) & (pl.col("blocks_kind") == "14-day block"),
        excludes_zero=(pl.col("lower") > 0) | (pl.col("upper") < 0),
    )
    print(
        f"\nPaired change, arm minus reference (points of capacity; negative is better), "
        f"headline rows. Each interval at {LEVEL:.3f}% (Bonferroni over {N_CONTRASTS} contrasts "
        f"of arms {', '.join(FAMILY_ARMS)}); arm P is a control at the same level; rows resampled "
        "by origin or calendar month are sensitivity rows outside the family."
    )
    for row in table.iter_rows(named=True):
        print(
            f"{row['arm']:3s} {row['metric']:10s} {row['scope']:18s} {row['blocks_kind']:14s} "
            f"{row['rows']:>9,} rows  {row['change']:+.4f} [{row['lower']:+.4f}, "
            f"{row['upper']:+.4f}]{'  family' if row['family'] else ''}",
            flush=True,
        )
    table.write_csv(paths.SCORE_DIR / "contrasts.csv")
    return table


def seed_scores(*, rows: pl.DataFrame, fit_dirs: dict[str, Path]) -> pl.DataFrame:
    """Print and return each seed's daylight CRPS on the headline rows, per arm and reference.

    The per-seed quantiles come from the fit files (MW, before the seed average), sorted within
    the row and zeroed by the export's night rule, and are scored on the headline rows that each
    seed covers.
    """
    headline = rows.filter(pl.col("headline")).select(*KEYS, "actual", "capacity_mw")
    out = []
    for name, folder in fit_dirs.items():
        files = sorted(folder.glob("refit=*_seed=*.parquet"))
        if not files:
            print(f"per-seed CRPS: {name} has no fit files in {folder}", flush=True)
            continue
        fits = pl.concat([pl.read_parquet(f) for f in files]).select(
            pl.col("time_series_id").cast(pl.Int8),
            valid_time="time",
            nwp_init_time="init_time",
            seed="seed",
            **{q: pl.col(q) for q in common.QUANTILES},
        )
        joined = headline.join(fits, on=KEYS, how="inner")
        night = export.night_mask(frame=joined)
        values = np.sort(joined.select(common.QUANTILES).to_numpy(), axis=1)
        values[night] = 0.0
        sorted_frame = joined.select("seed", "actual", "capacity_mw").with_columns(
            **{q: pl.Series(values[:, i]) for i, q in enumerate(common.QUANTILES)}
        )
        losses = per_row_losses(frame=sorted_frame, suffix="").with_columns(
            seed=sorted_frame["seed"]
        )
        for seed, frame in losses.group_by("seed", maintain_order=True):
            out.append(
                {
                    "source": name,
                    "seed": int(seed[0]),
                    "rows": frame.height,
                    "crps": mean_of(frame["score"]),
                    "nmae": mean_of(frame["mae_median"]),
                }
            )
    table = pl.DataFrame(out).sort("source", "seed") if out else pl.DataFrame()
    print("\nEach seed's daylight CRPS and normalised MAE on the headline rows it covers")
    print(table)
    if out:
        table.write_csv(paths.SCORE_DIR / "seed_scores.csv")
    return table


def verdict(*, fall: float, upper: float, placebo_holds: bool | None) -> str:
    """Return the pre-registered verdict: the first match in the plan's ordered list.

    Args:
        fall: The point estimate of the fall in the edge excess from the reference, in percent.
        upper: The upper end of the 14-day-block interval of the overall daylight CRPS change.
        placebo_holds: Whether |P - reference| is below half of |arm - reference|; None when no
            arm P was scored, which the rule treats as a failure.

    Returns:
        One of `not supported`, `small gain`, `refuted`, `supported`, and `partly supported`.
    """
    if upper >= GUARD_POINTS:
        return "not supported"
    if fall < EDGE_RULE_FALL_PCT and placebo_holds and upper < 0:
        return "small gain"
    if fall < EDGE_RULE_FALL_PCT:
        return "refuted"
    if placebo_holds and upper < 0:
        return "supported"
    return "partly supported"


def decisions(*, table: pl.DataFrame, edge: dict[str, float], arms: list[str]) -> None:
    """Print the placebo rule, each family arm's verdict, IX minus I, and the deliverable rule."""
    crps = table.filter(
        (pl.col("metric") == "score")
        & (pl.col("scope") == "all rows")
        & (pl.col("blocks_kind") == "14-day block")
    )
    change = dict(zip(crps["arm"], crps["change"], strict=True))
    upper = dict(zip(crps["arm"], crps["upper"], strict=True))
    lower = dict(zip(crps["arm"], crps["lower"], strict=True))
    print("\nPlacebo rule: the skill change is not separable from training noise when")
    print(f"|P - reference| >= {PLACEBO_SHARE} x |arm - reference| in daylight CRPS.")
    holds: dict[str, bool | None] = {}
    for arm in (a for a in FAMILY_ARMS if a in change):
        if "P" not in change:
            holds[arm] = None
            print(f"arm {arm}: no arm P scored, the placebo is treated as failed")
            continue
        holds[arm] = abs(change["P"]) < PLACEBO_SHARE * abs(change[arm])
        print(
            f"arm {arm}: change {change[arm]:+.4f}, P {change['P']:+.4f}; "
            f"separable from training noise: {holds[arm]}"
        )
    print(
        f"\nVerdict (first match wins): F = point-estimate fall in the edge excess; U = upper end "
        f"of the {LEVEL:.3f}% 14-day-block interval of the overall daylight CRPS change."
    )
    for arm in (a for a in FAMILY_ARMS if a in change):
        fall = edge[f"fall_{arm}"]
        label = verdict(fall=fall, upper=upper[arm], placebo_holds=holds[arm])
        steps = "met" if fall >= EDGE_RULE_FALL_PCT else "not met"
        print(
            f"arm {arm}: F {fall:.1f}%, U {upper[arm]:+.4f}, placebo holds {holds[arm]}; "
            f"verdict {label}; edge-step claim (F >= {EDGE_RULE_FALL_PCT}%) {steps}"
        )
        if not holds[arm]:
            print(
                f"arm {arm}: the skill change is not separable from training noise; "
                "the skill claim is inconclusive whatever its interval"
            )
    if "I" in change and "IX" in change:
        print(
            "\nArm IX minus arm I (reference values, not tests): fall in the edge excess "
            f"{edge['fall_IX'] - edge['fall_I']:+.1f} percentage points of the fall; edge excess "
            f"{edge['IX'] - edge['I']:+.3f} points of capacity; overall daylight CRPS change "
            f"{change['IX'] - change['I']:+.4f} points of capacity"
        )
    print(
        "\nDeliverable rule: an arm passes when its edge excess falls by "
        f"{EDGE_RULE_FALL_PCT:.0f}% or more and the upper end of its overall CRPS interval is "
        f"below +{GUARD_POINTS}."
    )
    passing = []
    for arm in (a for a in FAMILY_ARMS if a in arms):
        fall = edge[f"fall_{arm}"]
        passes = fall >= EDGE_RULE_FALL_PCT and upper[arm] < GUARD_POINTS
        print(
            f"arm {arm}: fall {fall:.1f}%, CRPS change {change[arm]:+.4f} "
            f"[{lower[arm]:+.4f}, {upper[arm]:+.4f}], passes: {passes}"
        )
        if passes:
            passing.append((fall, arm))
    chosen = max(passing)[1] if passing else "none (the stored file stays)"
    print(f"deliverable: {chosen}", flush=True)


def absolute_tables(*, rows: pl.DataFrame, arms: list[str]) -> None:
    """Print each file's scores, the climatology's CRPS, and the skill scores, by lead band."""
    headline = rows.filter(pl.col("headline"))
    sources = ("ref", *arms, "clim")
    measures = {
        "crps": "score",
        "nmae": "mae_median",
        "cover": "inside",
        "above_q99": "above",
        "below_q01": "below",
    }
    print("\nHeadline rows (valid time before 2026-07-01), by lead band")
    frames = []
    for band in (None, *BAND_LABELS):
        selected = headline if band is None else headline.filter(pl.col("band") == band)
        values: dict[str, float] = {
            f"{label}_{source}": mean_of(selected[f"{column}_{source}"])
            for source in sources
            for label, column in measures.items()
        }
        for source in ("ref", *arms):
            values[f"skill_{source}_pct"] = 100 * (
                1 - values[f"crps_{source}"] / values["crps_clim"]
            )
        for arm in arms:
            values[f"skill_gain_{arm}_points"] = (
                values[f"skill_{arm}_pct"] - values["skill_ref_pct"]
            )
        frames.append({"band": band or "all", "rows": selected.height, **values})
    table = pl.DataFrame(frames)
    print(
        table.select("band", "rows", pl.exclude("band", "rows").round(4)).transpose(
            include_header=True, header_name="measure", column_names="band"
        )
    )
    table.write_csv(paths.SCORE_DIR / "absolute_by_band.csv")

    print("\nDescriptive: origin months from 2026-07, all lead bands, rows with truth")
    months = (
        rows.filter(pl.col("month") >= "2026-07")
        .group_by("month")
        .agg(
            rows=pl.len(),
            **{f"crps_{s}": pl.col(f"score_{s}").mean() for s in sources},
            **{f"nmae_{s}": pl.col(f"mae_median_{s}").mean() for s in ("ref", *arms)},
        )
        .sort("month")
    )
    print(months.with_columns(pl.exclude("month", "rows").round(4)))
    months.write_csv(paths.SCORE_DIR / "descriptive_months.csv")
    outside = rows.filter(~pl.col("headline") & (pl.col("month") < "2026-07")).height
    print(f"rows in neither group (origin before 2026-07, valid time from 2026-07-01): {outside:,}")


def main() -> None:
    """Print the whole report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", choices=paths.ARMS, default=list(paths.ARMS))
    parser.add_argument("--reference", type=Path, default=common.OUTPUT_DIR / "solar.parquet")
    parser.add_argument(
        "--reference-fits", type=Path, default=common.FIT_DIR / "solar", help="Per-seed fit files."
    )
    parser.add_argument(
        "--refits",
        nargs="+",
        default=[f"{r:%Y-%m-%d}" for r in solar_fit.REFITS],
        help="Refit dates of the climatology (a smoke test passes its own).",
    )
    parser.add_argument("--resamples", type=int, default=72_000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(40)
    pl.Config.set_tbl_width_chars(220)
    arm_names: list[paths.ArmType] = args.arms
    arms: dict[str, pl.DataFrame] = {
        arm: pl.read_parquet(paths.export_path(arm=arm)) for arm in arm_names
    }
    first = next(iter(arms.values()))
    reference = pl.read_parquet(args.reference).join(
        first.select("time_series_id", "nwp_init_time").unique(),
        on=["time_series_id", "nwp_init_time"],
        how="semi",
    )
    for arm, frame in arms.items():
        assert frame.select(KEYS).sort(KEYS).equals(reference.select(KEYS).sort(KEYS)), (
            f"arm {arm} and the reference do not hold the same rows"
        )
    flags_dir = paths.inputs_dir(arm="P")
    flags = (
        pl.scan_parquet(
            [
                flags_dir / f"{s}.parquet"
                for s in pv_sites()
                .filter(pl.col("time_series_id").is_in(first["time_series_id"].unique().to_list()))[
                    "site"
                ]
                .to_list()
            ]
        )
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            nwp_init_time="init_time",
            valid_time="time",
            daylight="daylight",
        )
        .join(
            first.select("time_series_id", "nwp_init_time").unique().lazy(),
            on=["time_series_id", "nwp_init_time"],
            how="semi",
        )
        .collect()
    )
    print(f"reference file: {args.reference}; truth: cleaned power of `studies.power.scan_power`")
    print(f"data folder: {paths.DATA_DIR}; Bonferroni level {LEVEL:.3f}% over {N_CONTRASTS}")
    edge = edge_report(forecasts={"reference": reference, **arms})
    input_edge_report(
        runs=first["nwp_init_time"].unique().sort().to_list(),
        sites=first["time_series_id"].unique().cast(pl.Int32).to_list(),
    )
    refits = [datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits]
    rows = scored_rows(reference=reference, arms=arms, flags=flags, refits=refits)
    print(
        f"\nscored daylight rows with truth: {rows.height:,}; "
        f"headline {int(rows['headline'].sum()):,}"
    )
    absolute_tables(rows=rows, arms=list(arms))
    table = contrasts(rows=rows, arms=list(arms), resamples=args.resamples, workers=args.workers)
    seed_scores(
        rows=rows,
        fit_dirs={"reference": args.reference_fits, **{a: paths.fit_dir(arm=a) for a in arm_names}},
    )
    decisions(table=table, edge=edge, arms=list(arms))


if __name__ == "__main__":
    main()
