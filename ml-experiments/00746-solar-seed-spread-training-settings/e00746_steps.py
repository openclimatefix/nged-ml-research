"""Experiment 745's window-edge step statistic, for experiment 746's served and single-seed q50.

`knot_expressions`, `knot_statistics`, `knot_class`, `step_of`, and `sun_up_both_sides`, and the
constants above them, are copied unchanged from
`ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_kinks.py` at commit
`2a8cc12f2`, whose module docstring defines the statistics. In short: a knot at clock time `k` lies
between the half-hour ending at `k` and the half-hour ending at `k + 30 min`; the step statistic
`S(k)` is `min(|D_L|, |D_R|)` where the misses of the straight lines through the two half-hours
either side have opposite signs, and zero otherwise. The regime is 3-hourly when the stencil from
`k - 90 min` to `k + 90 min` lies at or before 144 hours after the 00 UTC run, 6-hourly when it lies
at or after, and the knot is left out otherwise. A solar knot is kept only when the sun is above the
horizon an hour before and an hour after it. Within a regime, an edge is a clock time that is a
multiple of the step, a midpoint lies halfway between, and every other clock time is a control.

`full_grid` and `edge_step_excess` are new here. `edge_step_excess` computes the point estimates of
experiment 745's `Ef_S_edge` and `Eo_S_edge`, which `e00745_kinks.bootstrap_profiles` gives as row 0
of its draws: the mean of `S` over the knots at each clock time, minus the unweighted mean of those
per-clock-time means over the control clock times, averaged without weights over the edge clock
times. `Ef` measures a forecast's
q50 and `Eo` observed power, at the same knots, and `dS = Ef - Eo`. No interval is computed.

The knots lie on each trajectory's full half-hourly grid, from 3 hours before its first forecast row
to 3 hours after its last, as experiment 745's served files hold every half-hour. On that grid:

- A scored row carries the forecast's q50.
- A half-hour with no forecast row (outside experiment 666's daylight flag) carries a q50 of zero,
  as the night does in a served file.
- A forecast row that is not scored (it lacks observed power or a climatology) carries no value, so
  every knot whose six half-hours include the row is dropped. Experiment 745 drops a knot that lacks
  observed power in the same way; a forecast row that lacks only a climatology is dropped here and
  kept by experiment 745.
- Observed power is the metered power at every half-hour of the grid, and a knot is dropped where
  observed power is missing at any of its six half-hours, as in experiment 745.

The forecast and observed power are divided by the farm's stored effective capacity (the unit of
experiment 742's scores) rather than by the backtest folder's `series_capacity.parquet`, and only
valid times before 2026-07-01 enter the grid, as in experiment 745's headline rows.
"""

from datetime import datetime, timedelta
from typing import Final

import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites
from studies.solar import zenith

THREE_HOURLY_UNTIL_MINUTES: Final[int] = 144 * 60
STENCIL_HALF_WIDTH_MINUTES: Final[int] = 90
SUN_MARGIN: Final[timedelta] = timedelta(minutes=60)
BY: Final[list[str]] = ["time_series_id", "nwp_init_time"]
"""The columns that identify one forecast trajectory (one farm and one 00 UTC run)."""
BATCH_COLUMNS: Final[int] = 6
"""Forecast columns measured per pass, to bound the memory of the window expressions."""
GRID_MARGIN: Final[timedelta] = timedelta(hours=3)
"""How far each trajectory's grid reaches before its first and after its last forecast row."""


def knot_expressions(*, value: str, by: list[str], suffix: str) -> list[pl.Expr]:
    """Return S, J, K, A, L, and C of the column `value` at each knot, named with `suffix`.

    Args:
        value: The column to measure.
        by: The columns that identify one trajectory.
        suffix: Appended to each output name, such as `_f` for the forecast.

    Returns:
        Expressions, null where the six half-hours around the knot are not all present.
    """
    x = pl.col(value)

    def at(offset: int) -> pl.Expr:
        """Return `x` at `offset` half-hours from the knot's own half-hour, within a trajectory."""
        return x.shift(-offset).over(by)

    def second(offset: int) -> pl.Expr:
        """Return the absolute second difference at the half-hour `offset` from the knot's own."""
        return (at(offset + 1) - 2 * at(offset) + at(offset - 1)).abs()

    left = at(1) - (2 * at(0) - at(-1))
    right = at(0) - (2 * at(1) - at(2))
    step = pl.when(left * right < 0).then(pl.min_horizontal(left.abs(), right.abs())).otherwise(0.0)
    before = (at(0) - at(-1)).abs()
    across = (at(1) - at(0)).abs()
    after = (at(2) - at(1)).abs()
    inner = (second(0) + second(1)) / 2
    return [
        step.alias(f"S{suffix}"),
        (across - (before + after) / 2).alias(f"J{suffix}"),
        (inner - (second(-1) + second(2)) / 2).alias(f"K{suffix}"),
        across.alias(f"A{suffix}"),
        ((before + after) / 2).alias(f"L{suffix}"),
        inner.alias(f"C{suffix}"),
    ]


def knot_statistics(*, frame: pl.DataFrame, by: list[str], values: dict[str, str]) -> pl.DataFrame:
    """Return the knot statistics of each column in `values` along each trajectory.

    Args:
        frame: Rows with the columns in `by`, `valid_time`, and the measured columns.
        by: The columns that identify one trajectory.
        values: Measured column to output suffix, such as `{"v": "_f", "o": "_o"}`.

    Returns:
        One row per knot that has all six half-hours, consecutive, with a non-null value of every
        measured column: the columns of `frame` other than the measured ones, and the statistics.
    """

    def gap_ok(offset: int) -> pl.Expr:
        """Return whether the half-hour at `offset` is exactly `offset` half-hours away."""
        shifted = pl.col("valid_time").shift(-offset).over(by)
        return (shifted - pl.col("valid_time")).dt.total_minutes() == 30 * offset

    consecutive = gap_ok(-2) & gap_ok(-1) & gap_ok(1) & gap_ok(2) & gap_ok(3)
    expressions = [
        e
        for value, suffix in values.items()
        for e in knot_expressions(value=value, by=by, suffix=suffix)
    ]
    names = [e.meta.output_name() for e in expressions]
    return (
        frame.sort(*by, "valid_time")
        .with_columns(
            pl.when(consecutive).then(e).alias(n) for e, n in zip(expressions, names, strict=True)
        )
        .drop(*values)
        .drop_nulls(names)
    )


def knot_class(*, minute: pl.Expr, step_minutes: int) -> pl.Expr:
    """Return the knot class of a clock time in a regime whose stamps are `step_minutes` apart."""
    phase = minute % step_minutes
    return (
        pl.when(phase == 0)
        .then(pl.lit("edge"))
        .when(phase == step_minutes // 2)
        .then(pl.lit("midpoint"))
        .otherwise(pl.lit("control"))
    )


def step_of(regime: str) -> int:
    """Return the stamp spacing in minutes of a regime."""
    return 180 if regime == "3h" else 360


def sun_up_both_sides(*, knots: pl.DataFrame) -> np.ndarray:
    """Return whether the sun is above the horizon an hour before and an hour after each knot."""
    keep = np.zeros(knots.height, dtype=bool)
    ids = knots["time_series_id"].to_numpy()
    for site in pv_sites().iter_rows(named=True):
        selected = np.flatnonzero(ids == site["time_series_id"])
        if len(selected) == 0:
            continue
        times = knots["valid_time"].gather(selected.tolist())
        unique = times.unique().sort()
        up = np.ones(len(unique), dtype=bool)
        for shift in (-SUN_MARGIN, SUN_MARGIN):
            angle = zenith(
                stamps=unique + shift, latitude=site["latitude"], longitude=site["longitude"]
            )
            up &= np.asarray(angle) < 90.0
        lookup = pl.DataFrame({"valid_time": unique, "up": up})
        keep[selected] = (
            pl.DataFrame({"valid_time": times}).join(lookup, on="valid_time", how="left")["up"]
        ).to_numpy()
    return keep


def full_grid(
    *, forecast_keys: pl.DataFrame, observed: pl.DataFrame, end: datetime
) -> pl.DataFrame:
    """Return every half-hour of each trajectory, with observed power and the forecast-row flag.

    Args:
        forecast_keys: Every forecast row's `time_series_id`, `nwp_init_time`, and `valid_time`.
        observed: Observed power, `time_series_id`, `valid_time`, and `observed` in points of
            capacity.
        end: The grid holds valid times before this instant only.

    Returns:
        One row per half-hour from `GRID_MARGIN` before each trajectory's first forecast row (but
        after its run) to `GRID_MARGIN` after its last, sorted, with `observed` (null where
        missing) and `forecast_row`.
    """
    half_hour = timedelta(minutes=30)
    spans = forecast_keys.group_by(BY).agg(
        start=pl.max_horizontal(
            pl.col("valid_time").min() - GRID_MARGIN, pl.col("nwp_init_time").first() + half_hour
        ),
        stop=pl.col("valid_time").max() + GRID_MARGIN,
    )
    return (
        spans.select(*BY, valid_time=pl.datetime_ranges("start", "stop", interval="30m"))
        .explode("valid_time")
        .filter(pl.col("valid_time") < end)
        .join(
            forecast_keys.select(*BY, "valid_time", forecast_row=pl.lit(value=True)),
            on=[*BY, "valid_time"],
            how="left",
            validate="1:1",
        )
        .join(observed, on=["time_series_id", "valid_time"], how="left", validate="m:1")
        .with_columns(pl.col("forecast_row").fill_null(value=False))
        .sort(*BY, "valid_time")
    )


def edge_step_excess(
    *, grid: pl.DataFrame, keys: pl.DataFrame, columns: dict[str, np.ndarray]
) -> dict[str, dict[str, float]]:
    """Return experiment 745's edge step excess of each forecast and of observed power, per regime.

    Args:
        grid: Every half-hour of each trajectory: `time_series_id`, `nwp_init_time`,
            `valid_time`, `observed` (points of capacity, null where missing), and `forecast_row`
            (whether the half-hour has a forecast row).
        keys: The scored rows' `time_series_id`, `nwp_init_time`, and `valid_time`.
        columns: Each forecast's q50 in points of capacity, aligned with `keys`.

    Returns:
        For each forecast, `{"3h": ..., "6h": ...}`: `Ef_S_edge`, the mean of the step statistic
        over the edge clock times minus its mean over the control clock times, in points of
        capacity. The key `observed` holds `Eo_S_edge`, measured on observed power at the same
        knots.
    """
    if "observed" in columns:
        msg = "no forecast may be named `observed`"
        raise ValueError(msg)
    located = grid.join(keys.with_row_index("row"), on=[*BY, "valid_time"], how="left")
    if located["row"].null_count() != located.height - keys.height:
        msg = "some scored rows are missing from the grid"
        raise ValueError(msg)
    row = located["row"].fill_null(-1).to_numpy().astype(np.int64)
    forecast_row = located["forecast_row"].to_numpy()
    names = list(columns)
    out: dict[str, dict[str, float]] = {}
    reference: pl.DataFrame | None = None
    keep: np.ndarray | None = None
    for start in range(0, len(names), BATCH_COLUMNS):
        batch = names[start : start + BATCH_COLUMNS]
        measured = {"observed": "_o"} | {f"v{i}": f"_{i}" for i in range(len(batch))}
        frame = located.select(*BY, "valid_time", "observed").with_columns(
            **{
                f"v{i}": pl.Series(
                    np.where(
                        row >= 0,
                        columns[name][np.maximum(row, 0)],
                        np.where(forecast_row, np.nan, 0.0),
                    )
                ).fill_nan(None)
                for i, name in enumerate(batch)
            }
        )
        knots = knot_statistics(frame=frame, by=BY, values=measured)
        lead = (pl.col("valid_time") - pl.col("nwp_init_time")).dt.total_minutes()
        knots = knots.select(
            *BY,
            "valid_time",
            *[f"S{suffix}" for suffix in measured.values()],
            regime=pl.when(lead + STENCIL_HALF_WIDTH_MINUTES <= THREE_HOURLY_UNTIL_MINUTES)
            .then(pl.lit("3h"))
            .when(lead - STENCIL_HALF_WIDTH_MINUTES >= THREE_HOURLY_UNTIL_MINUTES)
            .then(pl.lit("6h"))
            .otherwise(pl.lit("straddle")),
            minute=pl.col("valid_time").dt.hour().cast(pl.Int32) * 60
            + pl.col("valid_time").dt.minute().cast(pl.Int32),
        )
        if reference is None:
            reference = knots.select(*BY, "valid_time")
            keep = sun_up_both_sides(knots=knots) & (knots["regime"] != "straddle").to_numpy()
        elif not knots.select(*BY, "valid_time").equals(reference):
            msg = "the knots differ between forecasts on the same rows"
            raise ValueError(msg)
        assert keep is not None
        kept = knots.filter(pl.Series(keep))
        targets = [(f"S_{i}", name) for i, name in enumerate(batch)]
        if start == 0:
            targets.append(("S_o", "observed"))
        for statistic, name in targets:
            out[name] = {}
            for regime in ("3h", "6h"):
                per_minute = (
                    kept.filter(pl.col("regime") == regime)
                    .group_by("minute")
                    .agg(value=pl.col(statistic).mean())
                    .with_columns(
                        cls=knot_class(minute=pl.col("minute"), step_minutes=step_of(regime))
                    )
                )
                edge = per_minute.filter(pl.col("cls") == "edge")["value"]
                control = per_minute.filter(pl.col("cls") == "control")["value"]
                out[name][regime] = (
                    float(edge.mean()) - float(control.mean())  # ty: ignore[invalid-argument-type]
                    if len(edge) and len(control)
                    else float("nan")
                )
    return out
