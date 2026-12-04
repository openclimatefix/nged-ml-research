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

- **Jump H(k)**, the statistic of the step gate, grows in proportion to the step. A straight line
  is fitted by least squares to the three half-hours ending at `k - 60`, `k - 30`, and `k`, and
  another to the three ending at `k + 30`, `k + 60`, and `k + 90`; H is the right line's value at
  the knot minus the left line's. A step of height h gives `H = h`, and a straight line or any
  parabola gives `H = 0`. A change of slope c at the half-hour ending at `k` gives `H = c / 2`, and
  at the half-hour ending at `k + 30` gives `H = -c / 2`, because on half-hourly samples a step is
  exactly a pair of opposite corners at those two half-hours, so no statistic on these six samples
  can separate the two. The class summaries of H are the mean signed H, the mean `|H|`, and the
  root-mean-square excess `R = sign(d) sqrt(|d|)`, where `d` is the mean of `H^2` at the clock
  times of the class minus its mean at the control clock times. A step of height h at every edge
  over a background of noise adds `h^2` to the mean square, so R recovers h at any noise level,
  less what leaks into the controls. In the 3-hourly regime the stencil of every control knot
  reaches an edge, so a step h at every edge puts `13 h^2 / 144` into the control mean: R at the
  edges recovers 0.954 h, and R at the midpoints reads -0.30 h. The signed root also magnifies a
  small mean-square excess near zero, so R is read with its interval.
- **Step statistic S(k)**, a secondary diagnostic, ignores corners. `D_L = x(k+30) - (2 x(k) -
  x(k-30))` is the miss of a straight line through the two half-hours before the knot, and `D_R =
  x(k) - (2 x(k+30) - x(k+60))` the miss of a straight line through the two after. A step of height
  h gives `D_L = h` and `D_R = -h`; a change of slope at `k` or at `k + 30`, a straight line, and a
  parabola give a zero in one of the two or two misses of the same sign. S is `min(|D_L|, |D_R|)`
  where the two have opposite signs and zero otherwise.
- **Step excess J(k)** is `|x(k+30) - x(k)|` minus the mean of `|x(k) - x(k-30)|` and
  `|x(k+60) - x(k+30)|`, experiment 742's statistic. A change of slope gives J of half the change.
- **Corner excess K(k)** is the mean of the absolute second differences at the two half-hours either
  side of the knot (`C`), minus the same one half-hour further out. An isolated change of slope c
  at the half-hour ending at `k` or `k + 30` gives `K = c / 2`, but a step of height h gives
  `K = h`, so K mixes steps and corners, and `2K / L` equals the change of slope over the local
  slope only where the knot has a corner and no step.
- **A(k)** is `|x(k+30) - x(k)|`, and the local slope **L(k)** is the mean of the two neighbouring
  absolute changes.

Values are divided by the series' capacity (`series_capacity.parquet`) and reported in points of
capacity (percent). The regime is 3-hourly when the whole stencil, from `k - 90 min` to
`k + 90 min`, lies at or before 144 hours after the 00Z run, 6-hourly when it lies at or after, and
otherwise the knot is left out as straddling the change of step. Within a regime, a knot is an edge
at clock times that are multiples of the step, a midpoint at the window midpoints, and a control
everywhere else, except the knot 30 minutes before each edge and each midpoint, which is left out of
the controls because a corner at an edge or a midpoint moves its statistics. For the solar files, a
knot is kept only when the sun is above the horizon 90 minutes before and 90 minutes after it
(pvlib's apparent zenith, `studies.solar.zenith`), which covers the whole stencil and leaves out the
knots near sunrise or sunset and the night. Rows with a valid time on or after
2026-07-01 are excluded, as in experiment 742's headline rows.

Each statistic at one clock time is the mean over series, origins, and days. A class summary is the
unweighted mean, and the maximum, over the clock times of the class; the control mean is unweighted
too, so a solar control clock time near dawn with few knots counts as much as one at noon. Intervals
resample 14-day blocks of origins with replacement (`RESAMPLES` draws, 95% percentile intervals),
with one random generator per source seeded from `RANDOM_SEED` and the source's name. The calibrated
copies are also measured at the knots where experiment 683's lead bands change (leads of 23.5, 71.5,
and 167.5 hours from `power_fcst_init_time`), against the knots at the same clock time on the other
days of the trajectory.

`--selftest` checks the statistics on synthetic sequences with known answers before any file is
read, including a step on a noisy parabola and an end-to-end run of `bootstrap_profiles` on a
periodic staircase. `--reproduce-742` recomputes experiment 742's window-edge excess of q50 (3.489
and 0.229 points of capacity) with `knot_expressions` on experiment 742's own rows and asserts the
match. The calibration adds known steps to the q50 trajectories of experiment 666's solar file and
arm IX at two control clock times and prints how much of each step every statistic recovers.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    systemd-run --user --scope -p MemoryMax=48G -p MemorySwapMax=0 -p OOMPolicy=continue \
        taskset -c 0-7 uv run --no-sync python \
        ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_kinks.py
"""

import argparse
import sys
import zlib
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
SUN_MARGIN: Final[timedelta] = timedelta(minutes=90)
BANDS: Final[tuple[str, ...]] = ("q05", "q50", "q95")
STATISTICS: Final[tuple[str, ...]] = ("H", "Habs", "H2", "S", "J", "K", "A", "L")
EXCESSES: Final[tuple[str, ...]] = ("H", "Habs", "H2", "S", "J", "K")
"""The statistics whose excess over the control clock times is reported with intervals."""
BLOCK_DAYS: Final[int] = 14
BLOCK_ORIGIN: Final[datetime] = datetime(2025, 11, 1, tzinfo=UTC)
RESAMPLES: Final[int] = 2_000
VISIBILITY_FLOOR: Final[float] = 0.1
"""The root-mean-square step height R, in points of capacity, below which the gate counts a step as
invisible (approved by the maintainer on 2026-12-04)."""
GATE_SHARE: Final[float] = 0.1
"""The share of the reference forecast's step that the gate lets a candidate keep."""
GATE_PAIRS: Final[tuple[tuple[str, str], ...]] = (("Solar PLP arm IX (742)", "Solar PLP (666)"),)
"""(candidate, reference) pairs whose step gate is printed, as a check of the gate itself."""
RANDOM_SEED: Final[int] = 745
INJECTIONS: Final[tuple[float, ...]] = (0.1, 0.3, 0.5, 1.0)
"""Step heights, in points of capacity, added to q50 for the calibration."""
INJECT_FROM: Final[int] = 570
INJECT_TO: Final[int] = 840
"""The calibration adds its step to the half-hours ending after 09:30 and up to 14:00 UTC, so it
steps up at the 09:30 knot and down at the 14:00 knot, both control clock times in both regimes."""
CALIBRATION_SOURCES: Final[tuple[str, ...]] = ("Solar PLP (666)", "Solar PLP arm IX (742)")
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
    """Return H, Habs, H2, S, J, K, A, L, and C of the column `value` at each knot.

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

    # Least-squares lines through three half-hours, evaluated at the knot, half a step past the end.
    left_line = (at(-2) + at(-1) + at(0)) / 3 + 0.75 * (at(0) - at(-2))
    right_line = (at(1) + at(2) + at(3)) / 3 - 0.75 * (at(3) - at(1))
    jump = right_line - left_line
    left = at(1) - (2 * at(0) - at(-1))
    right = at(0) - (2 * at(1) - at(2))
    step = pl.when(left * right < 0).then(pl.min_horizontal(left.abs(), right.abs())).otherwise(0.0)
    before = (at(0) - at(-1)).abs()
    across = (at(1) - at(0)).abs()
    after = (at(2) - at(1)).abs()
    inner = (second(0) + second(1)) / 2
    return [
        jump.alias(f"H{suffix}"),
        jump.abs().alias(f"Habs{suffix}"),
        (jump * jump).alias(f"H2{suffix}"),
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
    """Return the knot class of a clock time in a regime whose stamps are `step_minutes` apart.

    The knot 30 minutes before an edge or a midpoint is `next to edge or midpoint` and belongs to
    no class that a summary uses.
    """
    phase = minute % step_minutes
    half = step_minutes // 2
    return (
        pl.when(phase == 0)
        .then(pl.lit("edge"))
        .when(phase == half)
        .then(pl.lit("midpoint"))
        .when((phase == step_minutes - 30) | (phase == half - 30))
        .then(pl.lit("next to edge or midpoint"))
        .otherwise(pl.lit("control"))
    )


def step_of(regime: str) -> int:
    """Return the stamp spacing in minutes of a regime."""
    return 180 if regime == "3h" else 360


def sun_up_both_sides(*, knots: pl.DataFrame) -> np.ndarray:
    """Return whether the sun is above the horizon `SUN_MARGIN` before and after each knot."""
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


def load_knots(
    *, source: Source, band: str, injections: tuple[float, ...] = ()
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Return the matched knots of one band of one source, with the counts of knots left out.

    Args:
        source: The forecast file.
        band: The quantile column.
        injections: Step heights added to copies of the forecast for the calibration; copy `i`
            gets suffix `_i<i>`.

    Returns:
        One row per kept knot: `time_series_id`, `power_fcst_init_time`, `valid_time`, `regime`,
        `minute`, `dst`, `lead_fcst` (minutes from `power_fcst_init_time`), and the statistics with
        suffixes `_f` (forecast), `_o` (observed), and `_i<i>`; and the counts.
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
    clock = pl.col("valid_time").dt.hour().cast(pl.Int32) * 60 + pl.col(
        "valid_time"
    ).dt.minute().cast(pl.Int32)
    inside = (clock > INJECT_FROM) & (clock <= INJECT_TO)
    frame = frame.with_columns(
        (pl.col("v") + pl.when(inside).then(height).otherwise(0.0)).alias(f"v{i}")
        for i, height in enumerate(injections)
    )
    values = {"v": "_f", "o": "_o"} | {f"v{i}": f"_i{i}" for i in range(len(injections))}
    knots = knot_statistics(
        frame=frame, by=["time_series_id", "power_fcst_init_time"], values=values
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
        counts["solar knots within 90 minutes of sunrise or sunset, or at night"] = int((~up).sum())
        knots = knots.filter(pl.Series(up))
    counts["kept knots"] = knots.height
    return knots.drop("nwp_init_time"), counts


def block_of(*, origin: pl.Expr) -> pl.Expr:
    """Return the 14-day block of origins, counted from `BLOCK_ORIGIN`."""
    return ((origin - pl.lit(BLOCK_ORIGIN)).dt.total_days() // BLOCK_DAYS).cast(pl.Int32)


def cell_sums(*, knots: pl.DataFrame) -> pl.DataFrame:
    """Return per 14-day block of origins, regime, and clock minute the count and statistic sums."""
    return knots.group_by(
        origin=block_of(origin=pl.col("power_fcst_init_time")), regime="regime", minute="minute"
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


def signed_root(values: np.ndarray) -> np.ndarray:
    """Return `sign(values) * sqrt(|values|)`, the step height of a mean-square excess."""
    return np.sign(values) * np.sqrt(np.abs(values))


def bootstrap_profiles(
    *, cells: pl.DataFrame, regime: str, generator: np.random.Generator
) -> pl.DataFrame:
    """Return the per-minute profile of one regime with block intervals on each excess.

    For each statistic in `EXCESSES` and side (`f` forecast, `o` observed), `E<side>_<stat>` is the
    value at the clock time minus the unweighted mean over the regime's control clock times, and
    `d<stat>` is `Ef - Eo`. `E<side>_R` is the signed root of `E<side>_H2`, the root-mean-square
    step height; its interval is the signed root of the interval of `E<side>_H2`.

    Args:
        cells: The output of `cell_sums`, whose `origin` is a 14-day block.
        regime: `3h` or `6h`.
        generator: The random generator for the block draws.

    Returns:
        One row per clock minute: `cls`, `n`, the raw means `<stat>_f` and `<stat>_o`, the
        excesses with `_lo` and `_hi` (2.5th and 97.5th percentiles of the draws), and for each
        class the class mean of every excess with its interval in columns named
        `class_<name>_<column>` (repeated on every row).
    """
    part = cells.filter(pl.col("regime") == regime)
    origins = part["origin"].unique().sort().to_list()
    minutes = part["minute"].unique().sort().to_list()
    o_index = np.searchsorted(np.array(origins), part["origin"].to_numpy())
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
        for side in ("f", "o"):
            profile[f"{stat}_{side}"] = means[f"{stat}_{side}"][0]
    for stat in EXCESSES:
        excess = {}
        for side in ("f", "o"):
            values = means[f"{stat}_{side}"]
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
    for name in [c for c in profile if "Ef_H2" in c or "Eo_H2" in c]:
        profile[name.replace("H2", "R")] = signed_root(np.asarray(profile[name]))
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
        for stat in ("R", "H", "Habs", "S", "J", "K"):
            names = (f"Ef_{stat}", f"Eo_{stat}") + (() if stat == "R" else (f"d{stat}",))
            for name in names:
                for end in ("", "_lo", "_hi"):
                    out[f"{name}_{klass}{end}"] = float(part[f"class_{klass}_{name}{end}"][0])
            if stat == "H":
                continue
            top = part.sort(f"Ef_{stat}", descending=True).row(0, named=True)
            out[f"Ef_{stat}_{klass}_max"] = float(top[f"Ef_{stat}"])
            out[f"Ef_{stat}_{klass}_max_lo"] = float(top[f"Ef_{stat}_lo"])
            out[f"Ef_{stat}_{klass}_max_at"] = f"{top['minute'] // 60:02d}:{top['minute'] % 60:02d}"
            out[f"Eo_{stat}_{klass}_at_max"] = float(top[f"Eo_{stat}"])
    return out


def band_boundary_table(*, knots: pl.DataFrame) -> pl.DataFrame:
    """Return the forecast's jump and step statistics at the lead-band boundary knots and controls.

    The controls are the knots at the same clock time on every other day of the trajectory, so the
    clock-time pattern of the forecast cancels. `R_f` is the root mean square of H.
    """
    return (
        boundary_knots(knots=knots)
        .group_by("kind")
        .agg(
            n=pl.len(),
            H_f=pl.col("H_f").mean(),
            Habs_f=pl.col("Habs_f").mean(),
            R_f=pl.col("H2_f").mean().sqrt(),
            S_f=pl.col("S_f").mean(),
            A_f=pl.col("A_f").mean(),
            J_f=pl.col("J_f").mean(),
            S_f_p95=pl.col("S_f").quantile(0.95),
        )
        .sort("kind")
    )


def boundary_knots(*, knots: pl.DataFrame) -> pl.DataFrame:
    """Return the knots at the clock times of the lead-band boundaries, each with its `kind`."""
    clock = (pl.col("lead_fcst") % 1440).cast(pl.Int32)
    boundary_clocks = sorted({lead % 1440 for lead in BAND_BOUNDARY_LEADS_MINUTES})
    return knots.filter(clock.is_in(boundary_clocks)).with_columns(
        kind=pl.when(pl.col("lead_fcst").is_in(BAND_BOUNDARY_LEADS_MINUTES))
        .then(pl.format("boundary at {} h", (pl.col("lead_fcst") / 60).round(1)))
        .otherwise(pl.lit("same clock time, other days"))
    )


def paired_boundaries(*, calibrated: pl.DataFrame, uncalibrated: pl.DataFrame) -> pl.DataFrame:
    """Return the calibrated copy's jump minus the uncalibrated file's, on the same knots."""
    keys = ["time_series_id", "power_fcst_init_time", "valid_time", "kind"]
    columns = ["H_f", "Habs_f", "S_f"]
    joined = calibrated.select(*keys, *columns).join(
        uncalibrated.select(*keys, *columns), on=keys, how="inner", suffix="_u"
    )
    return (
        joined.group_by("kind")
        .agg(
            n=pl.len(),
            mean_H_change=(pl.col("H_f") - pl.col("H_f_u")).mean(),
            mean_absH_change=(pl.col("Habs_f") - pl.col("Habs_f_u")).mean(),
            rms_H_change=((pl.col("H_f") - pl.col("H_f_u")) ** 2).mean().sqrt(),
            mean_S_change=(pl.col("S_f") - pl.col("S_f_u")).mean(),
        )
        .sort("kind")
    )


def _knot_row(*, values: np.ndarray, at: int = 6) -> dict[str, float]:
    """Return every statistic at the knot after half-hour `at` of one synthetic sequence."""
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    times = pl.datetime_range(
        t0, t0 + timedelta(minutes=30 * (len(values) - 1)), interval="30m", eager=True
    )
    frame = pl.DataFrame({"s": [0] * len(values), "valid_time": times, "v": values})
    return (
        knot_statistics(frame=frame, by=["s"], values={"v": ""})
        .filter(pl.col("valid_time") == times[at])
        .row(0, named=True)
    )


def selftest_exact() -> None:
    """Check H, S, J, and K on noise-free sequences with known answers."""
    index = np.arange(25, dtype=np.float64)
    knot = 12  # the half-hour ending 06:00; the knot lies between it and the next half-hour
    series = {
        "step": np.where(index <= knot, 0.0, 1.0),
        "corner_at_k": np.maximum(0.0, index - knot),
        "corner_at_k30": np.maximum(0.0, index - knot - 1),
        "corner_at_k_minus_30": np.maximum(0.0, index - knot + 1),
        "line": 0.3 * index,
        "parabola": 0.1 * (index - knot) ** 2,
        "step_on_parabola": 0.1 * (index - knot) ** 2 + np.where(index <= knot, 0.0, 0.7),
    }
    expected = {
        "step": {"H": 1.0, "S": 1.0, "J": 1.0, "K": 1.0},
        "corner_at_k": {"H": 0.5, "S": 0.0, "J": 0.5, "K": 0.5},
        "corner_at_k30": {"H": -0.5, "S": 0.0},
        "corner_at_k_minus_30": {"S": 0.0},
        "line": {"H": 0.0, "S": 0.0, "J": 0.0, "K": 0.0},
        "parabola": {"H": 0.0, "S": 0.0, "K": 0.0},
        "step_on_parabola": {"H": 0.7},
    }
    for name, values in series.items():
        row = _knot_row(values=values, at=knot)
        for stat, target in expected[name].items():
            if abs(row[stat] - target) > 1e-12:
                msg = f"{name}: {stat} is {row[stat]}, expected {target}"
                raise AssertionError(msg)


def selftest_noisy(generator: np.random.Generator) -> None:
    """Check that H recovers a 0.5 step on a noisy parabola, where S does not."""
    trajectories, length, knot, control, height = 4_000, 25, 12, 5, 0.5
    index = np.arange(length, dtype=np.float64)
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    times = pl.datetime_range(
        t0, t0 + timedelta(minutes=30 * (length - 1)), interval="30m", eager=True
    )
    curve = 0.05 * (index - knot) ** 2 + np.where(index <= knot, 0.0, height)
    values = curve[None, :] + generator.normal(0.0, 0.3, size=(trajectories, length))
    frame = pl.DataFrame(
        {
            "s": np.repeat(np.arange(trajectories), length),
            "valid_time": pl.concat([times] * trajectories),
            "v": values.ravel(),
        }
    )
    knots = knot_statistics(frame=frame, by=["s"], values={"v": ""})
    at_knot = knots.filter(pl.col("valid_time") == times[knot])
    at_control = knots.filter(pl.col("valid_time") == times[control])
    mean_h = float(at_knot["H"].mean())  # ty: ignore[invalid-argument-type]
    r = float(np.sqrt(at_knot["H2"].mean() - at_control["H2"].mean()))  # ty: ignore[unsupported-operator]
    s_excess = float(at_knot["S"].mean() - at_control["S"].mean())  # ty: ignore[unsupported-operator]
    if abs(mean_h - height) > 0.04 or abs(r - height) > 0.05:
        msg = f"noisy parabola: mean H {mean_h:.3f}, R {r:.3f}, expected {height}"
        raise AssertionError(msg)
    print(
        f"selftest, step {height} on a parabola with noise SD 0.3: mean H {mean_h:.3f}, "
        f"R {r:.3f}, S excess {s_excess:.3f}",
        flush=True,
    )


def selftest_bootstrap(generator: np.random.Generator) -> None:
    """Run `cell_sums`, `bootstrap_profiles`, and `summarise` on a periodic staircase.

    Each of 120 daily trajectories of 48 hours is a sinusoid plus noise, stepping by +0.4 or -0.4
    at every 3-hourly edge. In the 3-hourly regime the stencil of every control knot reaches an
    edge: a step h at the edges gives H = -h/12 at the 30-minute control and -5h/12 at the
    120-minute control, so the control mean of `H^2` carries `13 h^2 / 144`. R at the edges must
    therefore recover `h sqrt(131/144)` (0.954 h) and R at the midpoints `-h sqrt(13/144)`
    (-0.30 h), each within 0.05 and inside its interval.
    """
    height, origins = 0.4, 120
    pieces = []
    for day in range(origins):
        origin = datetime(2025, 11, 1, 12, tzinfo=UTC) + timedelta(days=day)
        times = pl.datetime_range(
            origin + timedelta(minutes=30), origin + timedelta(hours=48), interval="30m", eager=True
        )
        clock = (times.dt.hour().cast(pl.Int32) * 60 + times.dt.minute().cast(pl.Int32)).to_numpy()
        stair = height * (((clock - 30) // 180) % 2)
        hours = clock / 60.0
        pieces.append(
            pl.DataFrame(
                {
                    "time_series_id": 1,
                    "power_fcst_init_time": origin,
                    "valid_time": times,
                    "v": 5 * np.sin(2 * np.pi * hours / 24)
                    + stair
                    + generator.normal(0.0, 0.2, len(times)),
                    "o": generator.normal(0.0, 0.2, len(times)),
                }
            )
        )
    knots = knot_statistics(
        frame=pl.concat(pieces),
        by=["time_series_id", "power_fcst_init_time"],
        values={"v": "_f", "o": "_o"},
    ).with_columns(
        regime=pl.lit("3h"),
        minute=pl.col("valid_time").dt.hour().cast(pl.Int32) * 60
        + pl.col("valid_time").dt.minute().cast(pl.Int32),
    )
    summary = summarise(
        profile=bootstrap_profiles(cells=cell_sums(knots=knots), regime="3h", generator=generator)
    )
    edge, low, high, midpoint, mid_low, mid_high = (
        float(summary[f"Ef_R_{klass}{end}"])  # ty: ignore[invalid-argument-type]
        for klass in ("edge", "midpoint")
        for end in ("", "_lo", "_hi")
    )
    want_edge, want_mid = height * np.sqrt(131 / 144), -height * np.sqrt(13 / 144)
    if (
        abs(edge - want_edge) > 0.05
        or not low <= want_edge <= high
        or abs(midpoint - want_mid) > 0.05
        or not mid_low <= want_mid <= mid_high
    ):
        msg = f"staircase: Ef_R_edge {edge} [{low}, {high}], Ef_R_midpoint {midpoint}"
        raise AssertionError(msg)
    print(
        f"selftest, periodic staircase of {height}: Ef_R_edge {edge:.3f} [{low:.3f}, {high:.3f}]"
        f" (expected {want_edge:.3f}), Ef_R_midpoint {midpoint:.3f} [{mid_low:.3f}, {mid_high:.3f}]"
        f" (expected {want_mid:.3f})",
        flush=True,
    )


def selftest() -> None:
    """Run every self-test, and raise on any mismatch."""
    selftest_exact()
    print(
        "selftest passed: unit step H=S=J=K=1; corner at k H=J=K=0.5, S=0; corner at k+30 H=-0.5,"
        " S=0; corner at k-30 S=0; straight line H=S=J=K=0; parabola H=S=K=0; step 0.7 on a"
        " parabola H=0.7",
        flush=True,
    )
    generator = np.random.default_rng([RANDOM_SEED, 0])
    selftest_noisy(generator)
    selftest_bootstrap(generator)


def reproduce_742() -> None:
    """Recompute experiment 742's window-edge excess of q50 with `knot_expressions`, and assert.

    Experiment 742's rows: q50 at leads up to 144 hours from the 00Z run, valid times before
    2026-07-01, every half-hour (no sun filter), divided by the farm's stored effective capacity.
    Its excess is J at the 09:00, 12:00, and 15:00 knots (the half-hours ending 09:30, 12:30, and
    15:30), averaged over knots at each clock time, then over the three clock times.
    """
    targets = {"Solar PLP (666)": 3.489, "Solar PLP arm IX (742)": 0.229}
    capacity = pv_sites().select(
        pl.col("time_series_id").cast(pl.Int8),
        scale=pl.col("effective_capacity_mw").cast(pl.Float64),
    )
    by = ["time_series_id", "nwp_init_time"]
    for name, target in targets.items():
        frame = (
            pl.scan_parquet(forecast_path(spec=SOURCES[name].spec))
            .with_columns(pl.col("time_series_id").cast(pl.Int8))
            .filter(
                (pl.col("valid_time") < HEADLINE_END)
                & (
                    (pl.col("valid_time") - pl.col("nwp_init_time")).dt.total_minutes()
                    <= THREE_HOURLY_UNTIL_MINUTES
                )
            )
            .join(capacity.lazy(), on="time_series_id")
            .select(*by, "valid_time", v=100 * pl.col("q50").cast(pl.Float64) / pl.col("scale"))
            .collect()
            .sort(*by, "valid_time")
        )

        def gap_ok(offset: int) -> pl.Expr:
            shifted = pl.col("valid_time").shift(-offset).over(by)
            return (shifted - pl.col("valid_time")).dt.total_minutes() == 30 * offset

        j = next(
            e for e in knot_expressions(value="v", by=by, suffix="") if e.meta.output_name() == "J"
        )
        minute = pl.col("valid_time").dt.hour().cast(pl.Int32) * 60 + pl.col(
            "valid_time"
        ).dt.minute().cast(pl.Int32)
        per_edge = (
            frame.with_columns(
                pl.when(gap_ok(-1) & gap_ok(1) & gap_ok(2)).then(j).alias("J"), minute=minute
            )
            .filter(pl.col("minute").is_in(SOLAR_742_EDGES))
            .drop_nulls("J")
            .group_by("minute")
            .agg(pl.col("J").mean())
        )
        got = float(per_edge["J"].mean())  # ty: ignore[invalid-argument-type]
        print(
            f"reproduction of experiment 742's edge excess, {name}: {got:.4f} "
            f"(experiment 742: {target})",
            flush=True,
        )
        if abs(got - target) > 5e-4:
            msg = f"{name}: {got:.4f} does not reproduce experiment 742's {target}"
            raise AssertionError(msg)


def calibration_rows(*, name: str, knots: pl.DataFrame) -> list[dict[str, object]]:
    """Return how much of each injected step every statistic recovers, per regime.

    At the two injected knots, the step goes up at 09:30 and down at 14:00 UTC. `inferred` is
    `sqrt(mean H^2 after - mean H^2 before)`; `R before` and `R after` are the root-mean-square
    excess over the regime's other control clock times.
    """
    rows: list[dict[str, object]] = []
    for regime in ("3h", "6h"):
        part = knots.filter(pl.col("regime") == regime).with_columns(
            cls=knot_class(minute=pl.col("minute"), step_minutes=step_of(regime))
        )
        stats = [
            c for c in part.columns if c.startswith(("H_", "Habs_", "H2_", "S_")) and c[-2:] != "_o"
        ]
        means = part.group_by("minute", "cls").agg(pl.col(stats).mean())
        others = means.filter(
            (pl.col("cls") == "control") & ~pl.col("minute").is_in([INJECT_FROM, INJECT_TO])
        )
        for i, height in enumerate(INJECTIONS):
            for minute, direction in ((INJECT_FROM, "up"), (INJECT_TO, "down")):
                at = means.filter(pl.col("minute") == minute).row(0, named=True)

                def r(
                    suffix: str, at: dict[str, object] = at, others: pl.DataFrame = others
                ) -> float:
                    excess = float(at[f"H2{suffix}"]) - float(others[f"H2{suffix}"].mean())  # ty: ignore[invalid-argument-type]
                    return float(signed_root(np.array(excess)))

                rows.append(
                    {
                        "source": name,
                        "regime": regime,
                        "step": height,
                        "knot": f"{minute // 60:02d}:{minute % 60:02d} {direction}",
                        "signed H change": float(at[f"H_i{i}"]) - float(at["H_f"]),
                        "inferred step": float(
                            np.sqrt(max(0.0, float(at[f"H2_i{i}"]) - float(at["H2_f"])))
                        ),
                        "|H| change": float(at[f"Habs_i{i}"]) - float(at["Habs_f"]),
                        "S change": float(at[f"S_i{i}"]) - float(at["S_f"]),
                        "R before": r("_f"),
                        "R after": r(f"_i{i}"),
                    }
                )
    return rows


@dataclass
class Measured:
    """Everything measured on one source."""

    rows: list[dict[str, object]]
    profiles: list[pl.DataFrame]
    boundaries: list[pl.DataFrame]
    boundary_knots: dict[str, pl.DataFrame]
    shares: list[dict[str, object]]
    calibration: list[dict[str, object]]


def measure(*, name: str, source: Source) -> Measured:
    """Return the summaries, profiles, boundary tables, shares, and calibration of a source."""
    generator = np.random.default_rng([RANDOM_SEED, zlib.crc32(name.encode())])
    out = Measured([], [], [], {}, [], [])
    measured_at_boundaries = source.calibrated_of is not None or any(
        s.calibrated_of == name for s in SOURCES.values()
    )
    for band in BANDS:
        calibrate = band == "q50" and name in CALIBRATION_SOURCES
        knots, counts = load_knots(
            source=source, band=band, injections=INJECTIONS if calibrate else ()
        )
        print(f"{name} {band}: {counts}", flush=True)
        if calibrate:
            out.calibration += calibration_rows(name=name, knots=knots)
        cells = cell_sums(knots=knots)
        for regime in ("3h", "6h"):
            profile = bootstrap_profiles(cells=cells, regime=regime, generator=generator)
            out.profiles.append(
                profile.select(pl.exclude("^class_.*$")).with_columns(
                    source=pl.lit(name), band=pl.lit(band), regime=pl.lit(regime)
                )
            )
            edges = profile.filter(pl.col("minute").is_in(SOLAR_742_EDGES))
            out.rows.append(
                {
                    "source": name,
                    "band": band,
                    "regime": regime,
                    "knots": int(profile["n"].sum()),
                    **summarise(profile=profile),
                    "J_09_12_15_f": float(edges["J_f"].mean()) if edges.height else None,  # ty: ignore[invalid-argument-type]
                }
            )
        out.shares.extend(
            {"source": name, "band": band, "column": column}
            | own_control_share(knots=knots, column=column)
            for column in ("C_f", "C_o", "H2_f", "H2_o", "S_f", "S_o")
        )
        if measured_at_boundaries:
            out.boundaries.append(
                band_boundary_table(knots=knots).with_columns(
                    source=pl.lit(name), band=pl.lit(band)
                )
            )
            out.boundary_knots[band] = boundary_knots(knots=knots)
    return out


def day_boundary(*, name: str) -> pl.DataFrame:
    """Return H, J, S, and A of q50 and observed power at the knots around midnight, by season."""
    knots, _ = load_knots(source=SOURCES[name], band="q50")
    stats = [f"{s}_{side}" for s in ("H", "Habs", "J", "S", "A") for side in "fo"]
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
    from draws of 14-day blocks of origins. `R` is the root-mean-square step height.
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
            print(f"\n## Regime {regime}: root-mean-square step R, the gate's statistic")
            print(
                part.select(
                    "source",
                    "band",
                    "knots",
                    "Ef_R_edge",
                    "Ef_R_edge_lo",
                    "Ef_R_edge_hi",
                    "Eo_R_edge",
                    "Ef_R_edge_max",
                    "Ef_R_edge_max_lo",
                    "Ef_R_edge_max_at",
                    "Eo_R_edge_at_max",
                    "Ef_R_midpoint",
                    "Ef_R_midpoint_max",
                    "Ef_R_midpoint_max_at",
                    "Ef_Habs_edge",
                    "Ef_H_edge",
                    "Ef_H_edge_lo",
                    "Ef_H_edge_hi",
                )
            )
            for stat, label in (("S", "step statistic S"), ("J", "experiment 742's J")):
                print(f"\n## Regime {regime}: {label}, excess over the same side's control knots")
                print(
                    part.select(
                        "source",
                        "band",
                        f"{stat}_control_f",
                        f"Ef_{stat}_edge",
                        f"Ef_{stat}_edge_lo",
                        f"Ef_{stat}_edge_hi",
                        f"Eo_{stat}_edge",
                        f"Ef_{stat}_edge_max",
                        f"Ef_{stat}_edge_max_at",
                        f"Ef_{stat}_midpoint",
                    )
                )
            print(
                f"\n## Regime {regime}: corner excess K (mixes steps and corners), and 2K against"
                " the local slope L"
            )
            print(
                part.select(
                    "source",
                    "band",
                    "K_control_f",
                    "Ef_K_edge",
                    "Ef_K_edge_lo",
                    "Ef_K_edge_hi",
                    "Eo_K_edge",
                    "Ef_K_edge_max",
                    "Ef_K_edge_max_at",
                    "L_edge_f",
                    "A_edge_f",
                    (2 * pl.col("Ef_K_edge_max") / pl.col("L_edge_f")).alias("2K_max_over_L"),
                )
            )
        print("\n## Share of knots above the 95th percentile at the same regime's control knots")
        print(shares)
        print(
            "\n## Every clock time whose forecast mean-square jump excess has a 95% interval above"
            " zero and R of at least the visibility floor, with observed power's at the same time"
        )
        print(
            profiles.filter((pl.col("Ef_H2_lo") > 0) & (pl.col("Ef_R") >= VISIBILITY_FLOOR))
            .with_columns(knot_utc)
            .select(
                "source",
                "band",
                "regime",
                "knot_utc",
                "cls",
                "n",
                "Ef_R",
                "Ef_R_lo",
                "Ef_R_hi",
                "Eo_R",
                "Ef_H",
                "Ef_S",
                "Eo_S",
                "Ef_K",
                "A_f",
            )
            .sort("source", "band", "regime", "knot_utc")
        )


def gate_report(*, summary: pl.DataFrame) -> None:
    """Print the step gate of each pair in `GATE_PAIRS`, on R (the gate) and on S (secondary).

    The candidate's class excess `Ef_R_edge` may be at most `GATE_SHARE` of the reference's plus a
    floor, and so may its largest `Ef_R` at one edge clock time. The floor is the larger of
    `VISIBILITY_FLOOR` and the half-width of the candidate's own block interval on `Ef_R_edge`; the
    seed-noise floor needs the refits and is not available here. The same rule on S is printed for
    comparison.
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

                c, r = pick(candidate), pick(reference)
                row: dict[str, object] = {"candidate": candidate, "band": band, "regime": regime}
                for stat in ("R", "S"):

                    def number(frame: dict[str, object], key: str, stat: str = stat) -> float:
                        return float(frame[f"Ef_{stat}_{key}"])  # ty: ignore[invalid-argument-type]

                    floor = max(VISIBILITY_FLOOR, (number(c, "edge_hi") - number(c, "edge_lo")) / 2)
                    limit = GATE_SHARE * number(r, "edge") + floor
                    max_limit = GATE_SHARE * number(r, "edge_max") + floor
                    row |= {
                        f"{stat} edge": number(c, "edge"),
                        f"{stat} limit": limit,
                        f"{stat} max": number(c, "edge_max"),
                        f"{stat} at": c[f"Ef_{stat}_edge_max_at"],
                        f"{stat} max limit": max_limit,
                        f"{stat} passes": number(c, "edge") <= limit
                        and number(c, "edge_max") <= max_limit,
                    }
                rows.append(row)
    with pl.Config(tbl_rows=100, tbl_cols=20, tbl_width_chars=300, float_precision=3):
        print(
            f"\n## Step gate: R (the gate) and S (secondary) against own controls, floor ="
            f" max({VISIBILITY_FLOOR}, block half-width), {GATE_SHARE:.0%} of the reference"
        )
        print(pl.DataFrame(rows))


def main() -> None:
    """Measure every source, print the report, and write the tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--reproduce-742", action="store_true")
    parser.add_argument("--only", nargs="*", default=None, help="Measure only these sources.")
    args = parser.parse_args()
    selftest()
    if args.selftest:
        return
    reproduce_742()
    if args.reproduce_742:
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    measured: dict[str, Measured] = {}
    for name, source in SOURCES.items():
        if args.only is not None and name not in args.only:
            continue
        measured[name] = measure(name=name, source=source)
        print(f"done: {name}", file=sys.stderr, flush=True)
    summary = pl.DataFrame([r for m in measured.values() for r in m.rows])
    summary.write_csv(OUT_DIR / "kink_summary.csv")
    profile_table = pl.concat([p for m in measured.values() for p in m.profiles], how="diagonal")
    profile_table.write_csv(OUT_DIR / "kink_profiles.csv")
    share_table = pl.DataFrame([s for m in measured.values() for s in m.shares])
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
        gate_report(summary=summary)
    calibration = [c for m in measured.values() for c in m.calibration]
    with pl.Config(tbl_rows=200, tbl_cols=20, tbl_width_chars=250, float_precision=3):
        if calibration:
            table = pl.DataFrame(calibration)
            table.write_csv(OUT_DIR / "calibration.csv")
            print("\n## Calibration: known steps added to q50 at 09:30 (up) and 14:00 (down) UTC")
            print(table)
        boundaries = [b for m in measured.values() for b in m.boundaries]
        if boundaries:
            boundary_table = pl.concat(boundaries, how="diagonal")
            boundary_table.write_csv(OUT_DIR / "band_boundaries.csv")
            print("\n## Lead-band boundary knots (forecast only, points of capacity)")
            print(boundary_table)
        paired = [
            paired_boundaries(
                calibrated=m.boundary_knots[band],
                uncalibrated=measured[source.calibrated_of].boundary_knots[band],
            ).with_columns(source=pl.lit(name), band=pl.lit(band))
            for name, m in measured.items()
            if (source := SOURCES[name]).calibrated_of in measured
            for band in BANDS
        ]
        if paired:
            paired_table = pl.concat(paired)
            paired_table.write_csv(OUT_DIR / "paired_boundaries.csv")
            print("\n## Calibrated minus uncalibrated, on the same boundary knots")
            print(paired_table)
    print(f"\nrun finished {datetime.now(tz=UTC):%Y-%m-%d %H:%M} UTC")


if __name__ == "__main__":
    main()
