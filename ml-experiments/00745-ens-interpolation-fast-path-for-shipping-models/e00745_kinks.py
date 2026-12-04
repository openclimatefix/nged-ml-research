"""Measure window-edge steps and corners in the stored one-year backtest forecasts (descriptive).

The ECMWF ENS gives its weather every 3 hours up to a lead of 144 hours from the 00Z run, and every
6 hours after. A forecast whose inputs are held flat inside a weather window jumps where two windows
meet; a forecast whose inputs are interpolated linearly changes slope at the knots. This script
measures both in each stored forecast file and in observed power, and fits nothing.

The forecast is a sequence `x` of half-hourly values indexed by `valid_time`, the end of each
half-hour. A knot at clock time `k` lies between the half-hour ending at `k` and the half-hour
ending at `k + 30 min`. Every statistic is computed along one forecast trajectory (one series and
one origin), on the forecast and on observed power at the same series and valid times, and a knot
is kept only where all six half-hours from `k - 60` to `k + 90` are present and consecutive in both.
The forecast and observed power therefore share one set of knots.

- **Step statistic S(k)** ignores corners. `D_L = x(k+30) - (2 x(k) - x(k-30))` is the miss of a
  straight line through the two half-hours before the knot, and `D_R = x(k) - (2 x(k+30) - x(k+60))`
  the miss of a straight line through the two after. A step of height h gives `D_L = h` and
  `D_R = -h`; a change of slope at `k` or at `k + 30`, a straight line, and a parabola give a zero
  in one of the two or two misses of the same sign. S is `min(|D_L|, |D_R|)` where the two have
  opposite signs and zero otherwise.
- **Step excess J(k)** is `|x(k+30) - x(k)|` minus the mean of `|x(k) - x(k-30)|` and
  `|x(k+60) - x(k+30)|`, experiment 742's statistic. A change of slope gives J of half the change.
- **Corner excess K(k)** is the mean of the absolute second differences at the two half-hours either
  side of the knot (`C`), minus the same one half-hour further out. A change of slope of c gives
  `K = c / 2`, so `2K` is the change of slope.
- **A(k)** is `|x(k+30) - x(k)|`, and the local slope **L(k)** is the mean of the two neighbouring
  absolute changes.

Values are divided by the series' capacity (`series_capacity.parquet`) and reported in points of
capacity (percent). The regime is 3-hourly when the whole stencil, from `k - 90 min` to
`k + 90 min`, lies at or before 144 hours after the 00Z run, 6-hourly when it lies at or after, and
otherwise the knot is left out as straddling the change of step. Within a regime, a knot is an edge
at clock times that are multiples of the step, a midpoint at the window midpoints, and a control
everywhere else. For the solar files, a knot is kept only when the sun is above the horizon both an
hour before and an hour after it (pvlib's apparent zenith, `studies.solar.zenith`), which leaves out
the knots within an hour of sunrise or sunset and the night. Rows with a valid time on or after
2026-07-01 are excluded, as in experiment 742's headline rows.

Each statistic at one clock time is the mean over series, origins, and days. A class summary is the
unweighted mean, and the maximum, over the clock times of the class. Intervals resample origin days
with replacement (`RESAMPLES` draws, 95% percentile intervals) and are given for the excess of the
forecast over observed power. The calibrated copies are also measured at the knots where experiment
683's lead bands change (leads of 23.5, 71.5, and 167.5 hours from `power_fcst_init_time`), against
the knots at the same clock time on the other days of the trajectory.

`--selftest` checks the statistics on synthetic sequences with known answers before any file is
read.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    systemd-run --user --scope -p MemoryMax=32G -p MemorySwapMax=0 -p OOMPolicy=continue \
        taskset -c 0-7 uv run --no-sync python \
        ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_kinks.py
"""

import argparse
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites
from studies.solar import zenith
from studies.sources import ML_EXPERIMENTS_DATA_DIR

BACKTEST_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "backtest_year_2025-11_to_2026-10"
OUT_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00745-ens-interpolation-fast-path-for-shipping-models" / "kinks"
)
HEADLINE_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
THREE_HOURLY_UNTIL_MINUTES: Final[int] = 144 * 60
STENCIL_HALF_WIDTH_MINUTES: Final[int] = 90
SUN_MARGIN: Final[timedelta] = timedelta(minutes=60)
BANDS: Final[tuple[str, ...]] = ("q05", "q50", "q95")
STATISTICS: Final[tuple[str, ...]] = ("S", "J", "K", "A", "L")
RESAMPLES: Final[int] = 2_000
VISIBILITY_FLOOR: Final[float] = 0.1
"""The absolute step, in points of capacity, below which the gate counts a step as invisible."""
GATE_SHARE: Final[float] = 0.1
"""The share of the reference forecast's step that the gate lets a candidate keep."""
GATE_PAIRS: Final[tuple[tuple[str, str], ...]] = (("Solar PLP arm IX (742)", "Solar PLP (666)"),)
"""(candidate, reference) pairs whose step gate is printed, as a check of the gate itself."""
RANDOM_SEED: Final[int] = 745
DST: Final[pl.Expr] = (
    pl.col("valid_time").dt.convert_time_zone("Europe/London").dt.dst_offset().dt.total_minutes()
    > 0
)
"""Whether British Summer Time is in force at a row's `valid_time`."""
DAY_BOUNDARY_MINUTES: Final[tuple[int, ...]] = (1320, 1350, 1380, 1410, 0, 30, 60)
"""The knots from 22:00 to 01:00 UTC, around local midnight in both seasons."""
SOLAR_742_EDGES: Final[tuple[int, ...]] = (540, 720, 900)
"""The knots at 09:00, 12:00, and 15:00 UTC (minutes after midnight), experiment 742's edges."""
BAND_BOUNDARY_LEADS_MINUTES: Final[tuple[int, ...]] = (1410, 4290, 10050)
"""Knot leads from `power_fcst_init_time` where experiment 683's lead band changes (23.5, 71.5, and
167.5 hours: the last half-hour of a band ends there and the next half-hour is in the next band)."""


@dataclass(frozen=True)
class Source:
    """One forecast file to measure."""

    spec: str
    truth: str
    output: str | None = None
    solar: bool = False
    calibrated_of: str | None = None


def _e(experiment: str) -> Path:
    """Return the data folder of an earlier experiment from its five-digit id."""
    return next(ML_EXPERIMENTS_DATA_DIR.glob(f"{experiment}-*"))


SOURCES: Final[dict[str, Source]] = {
    "Primary NN v1 (677 step 5w, monthly, 3-seed mean)": Source(
        spec="677:backtests/step5w_with_injected_sp1.parquet",
        truth="ground_truth_primaries.parquet",
    ),
    "Primaries Candidate, NRA": Source(
        spec="primaries.parquet", truth="ground_truth_primaries.parquet", output="NRA"
    ),
    "Primaries Candidate, prevailing": Source(
        spec="primaries.parquet", truth="ground_truth_primaries.parquet", output="prevailing"
    ),
    "Primaries Candidate, prevailing, calibrated": Source(
        spec="primaries_calibrated.parquet",
        truth="ground_truth_primaries.parquet",
        output="prevailing",
        calibrated_of="Primaries Candidate, prevailing",
    ),
    "BSP lag network (669)": Source(spec="bsps.parquet", truth="ground_truth_bsps.parquet"),
    "BSP lag network (669), calibrated": Source(
        spec="bsps_calibrated.parquet",
        truth="ground_truth_bsps.parquet",
        calibrated_of="BSP lag network (669)",
    ),
    "GSP lag network (669)": Source(spec="gsps.parquet", truth="ground_truth_gsps.parquet"),
    "GSP lag network (669), calibrated": Source(
        spec="gsps_calibrated.parquet",
        truth="ground_truth_gsps.parquet",
        calibrated_of="GSP lag network (669)",
    ),
    "Wind S (666)": Source(spec="wind.parquet", truth="ground_truth_wind.parquet"),
    "Solar PLP (666)": Source(spec="solar.parquet", truth="ground_truth_solar.parquet", solar=True),
    "Solar PLP (666), calibrated": Source(
        spec="solar_calibrated.parquet",
        truth="ground_truth_solar.parquet",
        solar=True,
        calibrated_of="Solar PLP (666)",
    ),
    "Solar PLP arm IX (742)": Source(
        spec="solar_smooth_weather_inputs.parquet", truth="ground_truth_solar.parquet", solar=True
    ),
}
DEMAND_SOURCES: Final[tuple[str, ...]] = (
    "Primary NN v1 (677 step 5w, monthly, 3-seed mean)",
    "BSP lag network (669)",
    "GSP lag network (669)",
)
"""The demand forecasts whose day-boundary knots are split by season."""


def forecast_path(*, spec: str) -> Path:
    """Return the path of a forecast file named in `SOURCES`."""
    if ":" in spec:
        experiment, relative = spec.split(":", maxsplit=1)
        return _e(f"{int(experiment):05d}") / relative
    return BACKTEST_DIR / spec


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


def load_knots(*, source: Source, band: str) -> tuple[pl.DataFrame, dict[str, int]]:
    """Return the matched knots of one band of one source, with the counts of knots left out.

    Returns:
        One row per kept knot: `time_series_id`, `power_fcst_init_time`, `valid_time`, `regime`,
        `minute`, `dst`, `lead_fcst` (minutes from `power_fcst_init_time`), and the statistics with
        suffixes `_f` (forecast) and `_o` (observed); and the counts.
    """
    scan = pl.scan_parquet(forecast_path(spec=source.spec))
    names = scan.collect_schema().names()
    if source.output is not None:
        scan = scan.filter(pl.col("NRA_or_prevailing") == source.output)
    keys = ["time_series_id", "power_fcst_init_time", "nwp_init_time"]
    if "seed" in names:
        scan = scan.group_by(*keys, "valid_time").agg(pl.col(band).cast(pl.Float64).mean())
    capacity = pl.scan_parquet(BACKTEST_DIR / "series_capacity.parquet").select(
        pl.col("time_series_id").cast(pl.Int8), scale=pl.col("capacity").cast(pl.Float64)
    )
    truth = pl.scan_parquet(BACKTEST_DIR / source.truth).select(
        pl.col("time_series_id").cast(pl.Int8),
        "valid_time",
        power=pl.when(pl.col("power").is_finite()).then(pl.col("power").cast(pl.Float64)),
    )
    frame = (
        scan.with_columns(pl.col("time_series_id").cast(pl.Int8))
        .filter(pl.col("valid_time") < HEADLINE_END)
        .join(capacity, on="time_series_id", how="inner")
        .join(truth, on=["time_series_id", "valid_time"], how="left")
        .select(
            *keys,
            "valid_time",
            v=100 * pl.col(band).cast(pl.Float64) / pl.col("scale"),
            o=100 * pl.col("power") / pl.col("scale"),
        )
        .collect()
    )
    knots = knot_statistics(
        frame=frame, by=["time_series_id", "power_fcst_init_time"], values={"v": "_f", "o": "_o"}
    )
    counts = {"rows": frame.height, "matched knots": knots.height}
    lead = (pl.col("valid_time") - pl.col("nwp_init_time")).dt.total_minutes()
    knots = knots.with_columns(
        regime=pl.when(lead + STENCIL_HALF_WIDTH_MINUTES <= THREE_HOURLY_UNTIL_MINUTES)
        .then(pl.lit("3h"))
        .when(lead - STENCIL_HALF_WIDTH_MINUTES >= THREE_HOURLY_UNTIL_MINUTES)
        .then(pl.lit("6h"))
        .otherwise(pl.lit("straddle")),
        minute=pl.col("valid_time").dt.hour().cast(pl.Int32) * 60
        + pl.col("valid_time").dt.minute().cast(pl.Int32),
        dst=DST,
        lead_fcst=(pl.col("valid_time") - pl.col("power_fcst_init_time"))
        .dt.total_minutes()
        .cast(pl.Int32),
    )
    counts["straddling 144 h"] = int((knots["regime"] == "straddle").sum())
    knots = knots.filter(pl.col("regime") != "straddle")
    if source.solar:
        up = sun_up_both_sides(knots=knots)
        counts["solar knots within an hour of sunrise or sunset, or at night"] = int((~up).sum())
        knots = knots.filter(pl.Series(up))
    counts["kept knots"] = knots.height
    return knots.drop("nwp_init_time"), counts


def cell_sums(*, knots: pl.DataFrame) -> pl.DataFrame:
    """Return per origin day, regime, and clock minute the knot count and the statistic sums."""
    return knots.group_by(
        origin=pl.col("power_fcst_init_time").dt.date(), regime="regime", minute="minute"
    ).agg(
        n=pl.len(),
        **{f"{s}_{side}": pl.col(f"{s}_{side}").sum() for s in STATISTICS for side in ("f", "o")},
    )


def own_control_share(*, knots: pl.DataFrame, column: str) -> dict[str, float]:
    """Return per regime and class the share of knots above the 95th percentile at controls.

    The percentile is of the same column at the control knots of the same regime, so a class with
    no excess has a share near 0.05.
    """
    out: dict[str, float] = {}
    for regime in ("3h", "6h"):
        part = knots.filter(pl.col("regime") == regime).with_columns(
            cls=knot_class(minute=pl.col("minute"), step_minutes=step_of(regime))
        )
        threshold = part.filter(pl.col("cls") == "control")[column].quantile(0.95)
        for cls in ("edge", "midpoint"):
            values = part.filter(pl.col("cls") == cls)[column]
            out[f"{regime} {cls}"] = float((values > threshold).mean())  # ty: ignore[invalid-argument-type]
    return out


def bootstrap_profiles(
    *, cells: pl.DataFrame, regime: str, generator: np.random.Generator
) -> pl.DataFrame:
    """Return the per-minute profile of one regime with origin-day intervals on each excess.

    For each statistic and side (`f` forecast, `o` observed), `E<side>_<stat>` is the value at the
    clock time minus the unweighted mean over the regime's control clock times, and
    `d<stat>` is `Ef - Eo`, the forecast's clock-time excess beyond observed power's.

    Args:
        cells: The output of `cell_sums`.
        regime: `3h` or `6h`.
        generator: The random generator for the origin-day draws.

    Returns:
        One row per clock minute: `cls`, `n`, the raw means `<stat>_f` and `<stat>_o`, the
        excesses with `_lo` and `_hi` (2.5th and 97.5th percentiles of the draws), and for each
        class the class mean of every excess with its interval in columns named
        `class_<name>_<column>` (repeated on every row).
    """
    part = cells.filter(pl.col("regime") == regime)
    origins = part["origin"].unique().sort().to_list()
    minutes = part["minute"].unique().sort().to_list()
    o_index = np.searchsorted(np.array(origins, dtype="datetime64[D]"), part["origin"].to_numpy())
    m_index = np.searchsorted(np.array(minutes), part["minute"].to_numpy())
    shape = (len(origins), len(minutes))
    cls = (
        pl.DataFrame({"minute": minutes})
        .select(knot_class(minute=pl.col("minute"), step_minutes=step_of(regime)))
        .to_series()
        .to_numpy()
    )
    control = cls == "control"

    def grid(column: str) -> np.ndarray:
        matrix = np.zeros(shape)
        np.add.at(matrix, (o_index, m_index), part[column].to_numpy().astype(np.float64))
        return matrix

    counts = grid("n")
    weights = np.zeros((RESAMPLES + 1, len(origins)))
    weights[0] = 1.0  # row 0 is the full sample
    drawn = generator.integers(0, len(origins), size=(RESAMPLES, len(origins)))
    np.add.at(weights, (np.arange(1, RESAMPLES + 1)[:, None], drawn), 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        drawn_counts = weights @ counts
        means = {
            f"{stat}_{side}": (weights @ grid(f"{stat}_{side}")) / drawn_counts
            for stat in STATISTICS
            for side in ("f", "o")
        }
    profile: dict[str, object] = {"minute": minutes, "cls": cls, "n": counts.sum(axis=0)}
    for stat in STATISTICS:
        excess = {}
        for side in ("f", "o"):
            values = means[f"{stat}_{side}"]
            profile[f"{stat}_{side}"] = values[0]
            excess[f"E{side}_{stat}"] = values - np.nanmean(values[:, control], axis=1)[:, None]
        excess[f"d{stat}"] = excess[f"Ef_{stat}"] - excess[f"Eo_{stat}"]
        for name, values in excess.items():
            profile[name] = values[0]
            profile[f"{name}_lo"] = np.nanpercentile(values[1:], 2.5, axis=0)
            profile[f"{name}_hi"] = np.nanpercentile(values[1:], 97.5, axis=0)
            for klass in ("edge", "midpoint"):
                class_values = np.nanmean(values[:, cls == klass], axis=1)
                profile[f"class_{klass}_{name}"] = np.full(len(minutes), class_values[0])
                profile[f"class_{klass}_{name}_lo"] = np.full(
                    len(minutes), np.nanpercentile(class_values[1:], 2.5)
                )
                profile[f"class_{klass}_{name}_hi"] = np.full(
                    len(minutes), np.nanpercentile(class_values[1:], 97.5)
                )
    return pl.DataFrame(profile)


def summarise(*, profile: pl.DataFrame) -> dict[str, object]:
    """Return per class the raw means, the class excesses with intervals, and the largest excess.

    The mean over a class is the unweighted mean over its clock times. The largest excess at one
    clock time is given with its clock time and its interval.
    """
    out: dict[str, object] = {}
    for klass in ("edge", "midpoint", "control"):
        part = profile.filter(pl.col("cls") == klass)
        for stat in STATISTICS:
            for side in ("f", "o"):
                out[f"{stat}_{klass}_{side}"] = float(part[f"{stat}_{side}"].mean())  # ty: ignore[invalid-argument-type]
        if klass == "control":
            continue
        for stat in ("S", "J", "K"):
            for name in (f"Ef_{stat}", f"Eo_{stat}", f"d{stat}"):
                for end in ("", "_lo", "_hi"):
                    out[f"{name}_{klass}{end}"] = float(part[f"class_{klass}_{name}{end}"][0])
            top = part.sort(f"Ef_{stat}", descending=True).row(0, named=True)
            out[f"Ef_{stat}_{klass}_max"] = float(top[f"Ef_{stat}"])
            out[f"Ef_{stat}_{klass}_max_lo"] = float(top[f"Ef_{stat}_lo"])
            out[f"Ef_{stat}_{klass}_max_at"] = f"{top['minute'] // 60:02d}:{top['minute'] % 60:02d}"
            out[f"Eo_{stat}_{klass}_at_max"] = float(top[f"Eo_{stat}"])
    return out


def band_boundary_table(*, knots: pl.DataFrame) -> pl.DataFrame:
    """Return the forecast's mean S, A, and J at the lead-band boundary knots and at controls.

    The controls are the knots at the same clock time on every other day of the trajectory, so the
    clock-time pattern of the forecast cancels.
    """
    clock = (pl.col("lead_fcst") % 1440).cast(pl.Int32)
    boundary_clocks = sorted({lead % 1440 for lead in BAND_BOUNDARY_LEADS_MINUTES})
    part = knots.filter(clock.is_in(boundary_clocks)).with_columns(
        kind=pl.when(pl.col("lead_fcst").is_in(BAND_BOUNDARY_LEADS_MINUTES))
        .then(pl.format("boundary at {} h", (pl.col("lead_fcst") / 60).round(1)))
        .otherwise(pl.lit("same clock time, other days"))
    )
    return (
        part.group_by("kind")
        .agg(
            n=pl.len(),
            S_f=pl.col("S_f").mean(),
            A_f=pl.col("A_f").mean(),
            J_f=pl.col("J_f").mean(),
            S_f_p95=pl.col("S_f").quantile(0.95),
        )
        .sort("kind")
    )


def selftest() -> None:
    """Check S, J, and K on sequences with known answers, and raise on any mismatch."""
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    times = pl.datetime_range(t0, t0 + timedelta(hours=12), interval="30m", eager=True)
    n = len(times)
    index = np.arange(n, dtype=np.float64)
    knot = 12  # the half-hour ending 06:00; the knot lies between it and the next half-hour
    series = {
        "step": np.where(index <= knot, 0.0, 1.0),
        "corner_at_k": np.maximum(0.0, index - knot),
        "corner_at_k30": np.maximum(0.0, index - knot - 1),
        "corner_at_k_minus_30": np.maximum(0.0, index - knot + 1),
        "line": 0.3 * index,
        "parabola": 0.1 * (index - knot) ** 2,
    }
    expected = {
        "step": {"S": 1.0, "J": 1.0},
        "corner_at_k": {"S": 0.0, "J": 0.5, "K": 0.5},
        "corner_at_k30": {"S": 0.0},
        "corner_at_k_minus_30": {"S": 0.0},
        "line": {"S": 0.0, "J": 0.0, "K": 0.0},
        "parabola": {"S": 0.0, "K": 0.0},
    }
    six = datetime(2026, 1, 1, 6, tzinfo=UTC)
    for name, values in series.items():
        frame = pl.DataFrame({"s": [0] * n, "valid_time": times, "v": values})
        row = knot_statistics(frame=frame, by=["s"], values={"v": ""}).filter(
            pl.col("valid_time") == six
        )
        for stat, target in expected[name].items():
            got = row[stat].item()
            if abs(got - target) > 1e-12:
                msg = f"{name}: {stat} is {got}, expected {target}"
                raise AssertionError(msg)
    print(
        "selftest passed: unit step S=J=1; corner at k S=0, J=K=0.5; corners at k-30 and k+30 S=0;"
        " straight line S=J=K=0; parabola S=K=0",
        flush=True,
    )


def measure(
    *, name: str, source: Source, generator: np.random.Generator
) -> tuple[
    list[dict[str, object]], list[pl.DataFrame], list[pl.DataFrame], list[dict[str, object]]
]:
    """Return the summary rows, profiles, band-boundary tables, and corner shares of a source."""
    rows: list[dict[str, object]] = []
    profiles: list[pl.DataFrame] = []
    boundaries: list[pl.DataFrame] = []
    shares: list[dict[str, object]] = []
    measured_at_boundaries = source.calibrated_of is not None or any(
        s.calibrated_of == name for s in SOURCES.values()
    )
    for band in BANDS:
        knots, counts = load_knots(source=source, band=band)
        print(f"{name} {band}: {counts}", flush=True)
        cells = cell_sums(knots=knots)
        for regime in ("3h", "6h"):
            profile = bootstrap_profiles(cells=cells, regime=regime, generator=generator)
            profiles.append(
                profile.select(pl.exclude("^class_.*$")).with_columns(
                    source=pl.lit(name), band=pl.lit(band), regime=pl.lit(regime)
                )
            )
            edges = profile.filter(pl.col("minute").is_in(SOLAR_742_EDGES))
            rows.append(
                {
                    "source": name,
                    "band": band,
                    "regime": regime,
                    "knots": int(profile["n"].sum()),
                    **summarise(profile=profile),
                    "J_09_12_15_f": float(edges["J_f"].mean()) if edges.height else None,  # ty: ignore[invalid-argument-type]
                }
            )
        shares.extend(
            {"source": name, "band": band, "column": column}
            | own_control_share(knots=knots, column=column)
            for column in ("C_f", "C_o", "S_f", "S_o")
        )
        if measured_at_boundaries:
            boundaries.append(
                band_boundary_table(knots=knots).with_columns(
                    source=pl.lit(name), band=pl.lit(band)
                )
            )
    return rows, profiles, boundaries, shares


def day_boundary(*, name: str) -> pl.DataFrame:
    """Return J, S, and A of q50 and of observed power at the knots around midnight, by season."""
    knots, _ = load_knots(source=SOURCES[name], band="q50")
    stats = [f"{s}_{side}" for s in ("J", "S", "A") for side in "fo"]
    return (
        knots.filter((pl.col("regime") == "3h") & pl.col("minute").is_in(DAY_BOUNDARY_MINUTES))
        .group_by("dst", "minute")
        .agg(pl.len().alias("n"), *(pl.col(c).mean() for c in stats))
        .select(
            pl.lit(name).alias("source"),
            "dst",
            pl.format(
                "{}:{}",
                (pl.col("minute") // 60).cast(pl.String).str.zfill(2),
                (pl.col("minute") % 60).cast(pl.String).str.zfill(2),
            ).alias("knot_utc"),
            "n",
            *stats,
        )
        .sort("dst", "knot_utc")
    )


def report(
    *, summary: pl.DataFrame, profiles: pl.DataFrame, shares: pl.DataFrame, days: pl.DataFrame
) -> None:
    """Print the tables that the write-up quotes.

    `Ef` is the forecast's excess at a class or clock time over its own control clock times, `Eo`
    the same for observed power, and `d` their difference; `_lo` and `_hi` bound the 95% interval
    from origin-day draws.
    """
    knot_utc = pl.format(
        "{}:{}",
        (pl.col("minute") // 60).cast(pl.String).str.zfill(2),
        (pl.col("minute") % 60).cast(pl.String).str.zfill(2),
    ).alias("knot_utc")
    with pl.Config(tbl_rows=1000, tbl_cols=30, tbl_width_chars=320, float_precision=3):
        if days.height:
            print(
                "\n## q50 around midnight, 3-hourly regime, by season (points of capacity;"
                " dst true = British Summer Time; _f forecast, _o observed)"
            )
            print(days)
        for regime in ("3h", "6h"):
            part = summary.filter(pl.col("regime") == regime)
            for stat, label in (("S", "step statistic S"), ("J", "experiment 742's J")):
                print(f"\n## Regime {regime}: {label}, excess over the same side's control knots")
                print(
                    part.select(
                        "source",
                        "band",
                        "knots",
                        f"{stat}_control_f",
                        f"Ef_{stat}_edge",
                        f"Ef_{stat}_edge_lo",
                        f"Ef_{stat}_edge_hi",
                        f"Eo_{stat}_edge",
                        f"d{stat}_edge",
                        f"d{stat}_edge_lo",
                        f"d{stat}_edge_hi",
                        f"Ef_{stat}_edge_max",
                        f"Ef_{stat}_edge_max_lo",
                        f"Ef_{stat}_edge_max_at",
                        f"Eo_{stat}_edge_at_max",
                        f"Ef_{stat}_midpoint",
                        f"Ef_{stat}_midpoint_max",
                        f"Ef_{stat}_midpoint_max_at",
                    )
                )
            print(f"\n## Regime {regime}: corners K, and 2K against the local slope L")
            print(
                part.select(
                    "source",
                    "band",
                    "K_control_f",
                    "Ef_K_edge",
                    "Ef_K_edge_lo",
                    "Ef_K_edge_hi",
                    "Eo_K_edge",
                    "dK_edge",
                    "Ef_K_edge_max",
                    "Ef_K_edge_max_at",
                    "Ef_K_midpoint_max",
                    "Ef_K_midpoint_max_at",
                    "L_edge_f",
                    "A_edge_f",
                    (2 * pl.col("Ef_K_edge_max") / pl.col("L_edge_f")).alias("2K_max_over_L"),
                )
            )
        print("\n## Share of knots above the 95th percentile at the same regime's control knots")
        print(shares)
        print(
            "\n## Every clock time whose forecast step excess Ef_S has a 95% interval above zero, "
            "with observed power's excess at the same clock time"
        )
        print(
            profiles.filter(pl.col("Ef_S_lo") > 0)
            .with_columns(knot_utc)
            .select(
                "source",
                "band",
                "regime",
                "knot_utc",
                "cls",
                "n",
                "Ef_S",
                "Ef_S_lo",
                "Ef_S_hi",
                "Eo_S",
                "Eo_S_lo",
                "Eo_S_hi",
                "dS_lo",
                "Ef_J",
                "Eo_J",
                "Ef_K",
                "A_f",
            )
            .sort("source", "band", "regime", "knot_utc")
        )


def gate_report(*, summary: pl.DataFrame, profiles: pl.DataFrame) -> None:
    """Print the step gate of each pair in `GATE_PAIRS`, under the earlier rule and the new one.

    The earlier rule (J against observed power): the candidate's mean J over the edge clock times
    minus observed power's may be at most observed power's plus 10% of the reference's excess, and
    its largest J minus observed power's at one edge clock time at most 10% of the reference's.
    The new rule (S against the forecast's own control clock times): the candidate's class excess
    `Ef_S_edge` may be at most 10% of the reference's plus a floor, and so may its largest
    `Ef_S` at one edge clock time. The floor is the larger of `VISIBILITY_FLOOR` and the half-width
    of the candidate's own origin-day interval; the seed-noise floor (C10B against C10A) needs the
    refits and is not available here.
    """
    rows = []
    for candidate, reference in GATE_PAIRS:
        for band in BANDS:
            for regime in ("3h", "6h"):

                def pick(name: str, band: str = band, regime: str = regime) -> dict[str, object]:
                    return summary.filter(
                        (pl.col("source") == name)
                        & (pl.col("band") == band)
                        & (pl.col("regime") == regime)
                    ).row(0, named=True)

                def worst_raw(name: str, band: str = band, regime: str = regime) -> float:
                    part = profiles.filter(
                        (pl.col("source") == name)
                        & (pl.col("band") == band)
                        & (pl.col("regime") == regime)
                        & (pl.col("cls") == "edge")
                    )
                    return float((part["J_f"] - part["J_o"]).max())  # ty: ignore[invalid-argument-type]

                c, r = pick(candidate), pick(reference)
                old_mean = c["J_edge_f"] - c["J_edge_o"]
                old_limit = GATE_SHARE * (r["J_edge_f"] - r["J_edge_o"])
                old_max, old_max_limit = worst_raw(candidate), GATE_SHARE * worst_raw(reference)
                floor = max(VISIBILITY_FLOOR, (c["Ef_S_edge_hi"] - c["Ef_S_edge_lo"]) / 2)
                new_limit = GATE_SHARE * r["Ef_S_edge"] + floor
                new_max_limit = GATE_SHARE * r["Ef_S_edge_max"] + floor
                rows.append(
                    {
                        "candidate": candidate,
                        "band": band,
                        "regime": regime,
                        "old J mean excess": old_mean,
                        "old limit": old_limit,
                        "old max excess": old_max,
                        "old max limit": old_max_limit,
                        "old passes": old_mean <= old_limit and old_max <= old_max_limit,
                        "Ef_S_edge": c["Ef_S_edge"],
                        "new limit": new_limit,
                        "Ef_S_edge_max": c["Ef_S_edge_max"],
                        "at": c["Ef_S_edge_max_at"],
                        "new max limit": new_max_limit,
                        "new passes": c["Ef_S_edge"] <= new_limit
                        and c["Ef_S_edge_max"] <= new_max_limit,
                    }
                )
    with pl.Config(tbl_rows=100, tbl_cols=20, tbl_width_chars=300, float_precision=3):
        print(
            f"\n## Step gate, earlier rule (J against observed), new rule (S against own controls,"
            f" floor = max({VISIBILITY_FLOOR}, origin half-width))"
        )
        print(pl.DataFrame(rows))


def main() -> None:
    """Measure every source, print the report, and write the tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--only", nargs="*", default=None, help="Measure only these sources.")
    args = parser.parse_args()
    selftest()
    if args.selftest:
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generator = np.random.default_rng(RANDOM_SEED)
    rows: list[dict[str, object]] = []
    profiles: list[pl.DataFrame] = []
    boundaries: list[pl.DataFrame] = []
    shares: list[dict[str, object]] = []
    for name, source in SOURCES.items():
        if args.only is not None and name not in args.only:
            continue
        r, p, b, s = measure(name=name, source=source, generator=generator)
        rows += r
        profiles += p
        boundaries += b
        shares += s
        print(f"done: {name}", file=sys.stderr, flush=True)
    summary = pl.DataFrame(rows)
    summary.write_csv(OUT_DIR / "kink_summary.csv")
    profile_table = pl.concat(profiles, how="diagonal")
    profile_table.write_csv(OUT_DIR / "kink_profiles.csv")
    share_table = pl.DataFrame(shares)
    share_table.write_csv(OUT_DIR / "corner_shares.csv")
    days = (
        pl.concat([day_boundary(name=n) for n in DEMAND_SOURCES])
        if args.only is None
        else pl.DataFrame()
    )
    if days.height:
        days.write_csv(OUT_DIR / "day_boundary.csv")
    report(summary=summary, profiles=profile_table, shares=share_table, days=days)
    if all(n in summary["source"].to_list() for pair in GATE_PAIRS for n in pair):
        gate_report(summary=summary, profiles=profile_table)
    if boundaries:
        boundary_table = pl.concat(boundaries, how="diagonal")
        boundary_table.write_csv(OUT_DIR / "band_boundaries.csv")
        with pl.Config(tbl_rows=200, tbl_cols=20, tbl_width_chars=250, float_precision=3):
            print("\n## Lead-band boundary knots (forecast only, points of capacity)")
            print(
                boundary_table.select("source", "band", "kind", "n", "S_f", "S_f_p95", "A_f", "J_f")
            )
    print(f"\nrun finished {datetime.now(tz=UTC):%Y-%m-%d %H:%M} UTC")


if __name__ == "__main__":
    main()
