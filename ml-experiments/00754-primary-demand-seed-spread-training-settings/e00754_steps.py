"""Experiment 745's window-edge step statistic, adapted to demand for experiment 754.

`knot_expressions`, `knot_statistics`, `knot_class`, and `step_of` are copied unchanged from
`ml-experiments/00746-solar-seed-spread-training-settings/e00746_steps.py` at commit `75ab6a530`,
which copied them from experiment 745's `e00745_kinks.py`; that module's docstring defines the
statistics. In short: a knot at clock time `k` lies between the half-hour ending at `k` and the
half-hour ending at `k + 30 min`; the step statistic `S(k)` is `min(|D_L|, |D_R|)` where the misses
of the straight lines through the two half-hours either side have opposite signs, and zero
otherwise. The regime is 3-hourly when the stencil from `k - 90 min` to `k + 90 min` lies at or
before 144 hours after the 00 UTC run, 6-hourly when it lies at or after, and the knot is left out
otherwise. Within a regime, an edge is a clock time (UTC) that is a multiple of the step, a
midpoint lies halfway between, and every other clock time is a control.

Differences from experiment 746's module: there is no sun rule and no night-zero fill (demand has
no night), each trajectory is keyed by `time_series_id` and `nwp_init_time`, values are in points
of effective capacity, and the statistic is returned as per-clock-time sums and counts
(`knot_minute_sums`) so that refits can be pooled by adding them. `excess` turns the pooled sums
into experiment 745's `Ef_S_edge`: the mean of `S` over the knots at each clock time, minus the
unweighted mean of those per-clock-time means over the control clock times, averaged without
weights over the edge clock times. The statistic is read per group of Primaries.

Only the scored rows enter: a knot needs six consecutive half-hours of one trajectory, each with
a forecast and observed power, so a row without observed power drops every knot whose stencil
includes it.
"""

from typing import Final

import numpy as np
import polars as pl

THREE_HOURLY_UNTIL_MINUTES: Final[int] = 144 * 60
STENCIL_HALF_WIDTH_MINUTES: Final[int] = 90
BY: Final[list[str]] = ["time_series_id", "nwp_init_time"]
"""The columns that identify one forecast trajectory (one Primary and one 00 UTC run)."""
BATCH_COLUMNS: Final[int] = 6
"""Forecast columns measured per pass, to bound the memory of the window expressions."""
OBSERVED: Final[str] = "observed"
REGIMES: Final[tuple[str, ...]] = ("3h", "6h")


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


def knot_minute_sums(
    *,
    keys: pl.DataFrame,
    group: np.ndarray,
    observed: np.ndarray,
    columns: dict[str, np.ndarray],
) -> pl.DataFrame:
    """Return, per group, regime, and clock time, the sum and count of the step statistic.

    Args:
        keys: The scored rows' `time_series_id`, `nwp_init_time`, and `valid_time`.
        group: Each row's group label (a string array), aligned with `keys`.
        observed: Observed power in points of capacity, aligned with `keys`.
        columns: Each forecast's q50 in points of capacity, aligned with `keys`. No name may be
            `observed`.

    Returns:
        Rows `name`, `group`, `regime`, `minute`, `total`, and `n`, where `name` is `observed` or a
        key of `columns`, `minute` is the UTC clock time in minutes after midnight, `total` the sum
        of `S` over the knots, and `n` their number.
    """
    if OBSERVED in columns:
        msg = "no forecast may be named `observed`"
        raise ValueError(msg)
    names = list(columns)
    parts: list[pl.DataFrame] = []
    reference: pl.DataFrame | None = None
    for start in range(0, len(names), BATCH_COLUMNS):
        batch = names[start : start + BATCH_COLUMNS]
        frame = keys.select(*BY, "valid_time").with_columns(
            group=pl.Series(group),
            observed=pl.Series(observed).fill_nan(None),
            **{f"v{i}": pl.Series(columns[name]).fill_nan(None) for i, name in enumerate(batch)},
        )
        measured = {OBSERVED: "_o"} | {f"v{i}": f"_{i}" for i in range(len(batch))}
        knots = knot_statistics(frame=frame, by=BY, values=measured)
        lead = (pl.col("valid_time") - pl.col("nwp_init_time")).dt.total_minutes()
        knots = knots.select(
            *BY,
            "valid_time",
            "group",
            *[f"S{suffix}" for suffix in measured.values()],
            regime=pl.when(lead + STENCIL_HALF_WIDTH_MINUTES <= THREE_HOURLY_UNTIL_MINUTES)
            .then(pl.lit("3h"))
            .when(lead - STENCIL_HALF_WIDTH_MINUTES >= THREE_HOURLY_UNTIL_MINUTES)
            .then(pl.lit("6h"))
            .otherwise(pl.lit("straddle")),
            minute=pl.col("valid_time").dt.hour().cast(pl.Int32) * 60
            + pl.col("valid_time").dt.minute().cast(pl.Int32),
        ).filter(pl.col("regime") != "straddle")
        positions = knots.select(*BY, "valid_time")
        if reference is None:
            reference = positions
        elif not positions.equals(reference):
            msg = "the knots differ between forecasts on the same rows"
            raise ValueError(msg)
        targets = [(f"S_{i}", name) for i, name in enumerate(batch)]
        if start == 0:
            targets.append(("S_o", OBSERVED))
        parts.extend(
            knots.group_by("group", "regime", "minute")
            .agg(total=pl.col(statistic).sum(), n=pl.len())
            .with_columns(name=pl.lit(name))
            for statistic, name in targets
        )
    return pl.concat(parts).select("name", "group", "regime", "minute", "total", "n")


def pool_sums(*, parts: list[pl.DataFrame]) -> pl.DataFrame:
    """Return the sum over refits of several `knot_minute_sums` frames."""
    return (
        pl.concat(parts)
        .group_by("name", "group", "regime", "minute")
        .agg(total=pl.col("total").sum(), n=pl.col("n").sum())
        .sort("name", "group", "regime", "minute")
    )


def excess(*, sums: pl.DataFrame) -> pl.DataFrame:
    """Return the edge step excess of each name, group, and regime from pooled sums.

    Args:
        sums: Pooled `knot_minute_sums` rows.

    Returns:
        Rows `name`, `group`, `regime`, and `excess`: the mean of the per-clock-time mean `S` over
        the edge clock times minus its mean over the control clock times (NaN if either is empty).
    """
    out = []
    for regime in REGIMES:
        per_minute = (
            sums.filter(pl.col("regime") == regime)
            .with_columns(value=pl.col("total") / pl.col("n"))
            .with_columns(cls=knot_class(minute=pl.col("minute"), step_minutes=step_of(regime)))
        )
        out.append(
            per_minute.group_by("name", "group", "regime")
            .agg(
                edge=pl.col("value").filter(pl.col("cls") == "edge").mean(),
                control=pl.col("value").filter(pl.col("cls") == "control").mean(),
            )
            .select("name", "group", "regime", excess=pl.col("edge") - pl.col("control"))
        )
    return pl.concat(out).sort("name", "group", "regime")


def check_known_answer() -> None:
    """Raise unless a synthetic step is found at its knot and a straight line has no step.

    One trajectory of 20 half-hours at 2026-01-01 12:00 UTC from the 00 UTC run (lead 12 h, in the
    3-hourly regime). The line `v = 10 + 2 k` has no step at any knot. The line with its second
    half shifted up by 5 (the jump lies between 16:30 and 17:00) has a step statistic of 5 at the
    knot of 16:30 and 0 at every other knot: the misses of the two straight lines through the
    half-hours either side are 5 and -5, and S is the smaller magnitude.
    """
    from datetime import UTC, datetime, timedelta

    run = datetime(2026, 1, 1, tzinfo=UTC)
    stamps = [run + timedelta(hours=12, minutes=30 * k) for k in range(20)]
    keys = pl.DataFrame(
        {
            "time_series_id": [1] * 20,
            "nwp_init_time": [run] * 20,
            "valid_time": stamps,
        }
    ).with_columns(pl.col("time_series_id").cast(pl.Int64))
    line = np.array([10.0 + 2.0 * k for k in range(20)])
    stepped = line.copy()
    stepped[10:] += 5.0  # the jump lies between the half-hours at 16:30 and 17:00 UTC
    sums = knot_minute_sums(
        keys=keys,
        group=np.array(["g"] * 20),
        observed=line,
        columns={"line": line, "stepped": stepped},
    )
    flat = sums.filter(pl.col("name") == "line")
    assert flat["total"].sum() == 0.0, flat
    jumped = sums.filter(pl.col("name") == "stepped")
    nonzero = jumped.filter(pl.col("total") != 0.0)
    assert nonzero.height == 1, nonzero
    assert nonzero["minute"][0] == 16 * 60 + 30, nonzero
    assert nonzero["total"][0] == 5.0, nonzero
    assert nonzero["n"][0] == 1, nonzero
    assert (jumped["n"] == 1).all(), jumped
    assert (sums.filter(pl.col("name") == "observed")["total"].sum()) == 0.0
    print(
        f"step statistic: a straight line has total step {flat['total'].sum()}, "
        f"a line with a jump {float(jumped['total'].sum()):.2f} over "
        f"{int(jumped['n'].sum())} knots",
        flush=True,
    )
