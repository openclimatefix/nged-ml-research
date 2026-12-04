"""Measure window-edge steps and corners in the stored one-year backtest forecasts (descriptive).

The ECMWF ENS gives its weather every 3 hours up to a lead of 144 hours from the 00Z run, and every
6 hours after. A forecast whose inputs are held flat inside a weather window jumps where two windows
meet; a forecast whose inputs are interpolated linearly changes slope at the knots. This script
measures both in each stored forecast file and in observed power, and fits nothing.

The statistics generalise experiment 742's edge excess. The forecast is a sequence `x` of
half-hourly values indexed by `valid_time`, the end of each half-hour. A knot at clock time `k`
lies between the half-hour ending at `k` and the half-hour ending at `k + 30 min`.

- **Step excess J(k)** is `|x(k+30) - x(k)|` minus the mean of `|x(k) - x(k-30)|` and
  `|x(k+60) - x(k+30)|`: the change across the knot minus the changes either side.
- **Corner excess K(k)** is the mean of the absolute second differences at the two half-hours
  either side of the knot, minus the mean of the absolute second differences one half-hour further
  out. The absolute second difference at the half-hour ending `v` is
  `|x(v+30) - 2 x(v) + x(v-30)|`.

Each value is divided by the series' capacity (`series_capacity.parquet`) and reported in points of
capacity (percent). The knot's regime is 3-hourly when `k - nwp_init_time` is at most 144 hours and
6-hourly after. Within a regime, a knot is an edge (a window edge, which is also a stamp of an
instantaneous variable) at clock times that are multiples of the step, a midpoint at the window
midpoints, and a control everywhere else. Observed power has no regime, so its value at a clock
time serves both regimes. Each source's statistic at one clock time is the mean over every series,
origin, and day; the class summary is the unweighted mean, and the maximum, over the clock times of
the class.

Rows with a valid time on or after 2026-07-01 are excluded, as in experiment 742's headline rows.
`--selftest` checks the statistics on synthetic sequences with known answers before any file is
read.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    systemd-run --user --scope -p MemoryMax=24G -p OOMPolicy=continue \
        taskset -c 0-7 uv run --no-sync python \
        ml-experiments/00745-ens-interpolation-fast-path-for-shipping-models/e00745_kinks.py
"""

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Literal

import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

type StatisticType = Literal["J", "K"]
type KnotClassType = Literal["edge", "midpoint", "control"]

BACKTEST_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "backtest_year_2025-11_to_2026-10"
OUT_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00745-ens-interpolation-fast-path-for-shipping-models" / "kinks"
)
HEADLINE_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
HEADLINE_START: Final[datetime] = datetime(2025, 11, 1, tzinfo=UTC)
THREE_HOURLY_UNTIL_MINUTES: Final[int] = 144 * 60
BANDS: Final[tuple[str, ...]] = ("q05", "q50", "q95")
DST: Final[pl.Expr] = (
    pl.col("valid_time").dt.convert_time_zone("Europe/London").dt.dst_offset().dt.total_minutes()
    > 0
)
"""Whether British Summer Time is in force at a row's `valid_time`."""
DAY_BOUNDARY_MINUTES: Final[tuple[int, ...]] = (1320, 1350, 1380, 1410, 0, 30, 60)
"""The knots from 22:00 to 01:00 UTC, around local midnight in both seasons."""
DEMAND_SOURCES: Final[dict[str, str]] = {
    "Primary NN v1 (677 step 5w, monthly, 3-seed mean)": "ground_truth_primaries.parquet",
    "BSP lag network (669)": "ground_truth_bsps.parquet",
    "GSP lag network (669)": "ground_truth_gsps.parquet",
}
"""The demand forecasts whose day-boundary knots are split by season."""
SOLAR_742_EDGES: Final[tuple[int, ...]] = (540, 720, 900)
"""The knots at 09:00, 12:00, and 15:00 UTC (minutes after midnight), experiment 742's edges."""


def _e(experiment: str) -> Path:
    """Return the data folder of an earlier experiment from its five-digit id."""
    return next(ML_EXPERIMENTS_DATA_DIR.glob(f"{experiment}-*"))


SOURCES: Final[dict[str, tuple[str, str, str | None]]] = {
    # name: (forecast file, ground-truth file, filter on `NRA_or_prevailing`)
    "Primary NN v1 (677 step 5w, monthly, 3-seed mean)": (
        "677:backtests/step5w_with_injected_sp1.parquet",
        "ground_truth_primaries.parquet",
        None,
    ),
    "Primaries Candidate, NRA": ("primaries.parquet", "ground_truth_primaries.parquet", "NRA"),
    "Primaries Candidate, prevailing": (
        "primaries.parquet",
        "ground_truth_primaries.parquet",
        "prevailing",
    ),
    "BSP lag network (669)": ("bsps.parquet", "ground_truth_bsps.parquet", None),
    "GSP lag network (669)": ("gsps.parquet", "ground_truth_gsps.parquet", None),
    "Wind S (666)": ("wind.parquet", "ground_truth_wind.parquet", None),
    "Solar PLP (666)": ("solar.parquet", "ground_truth_solar.parquet", None),
    "Solar PLP arm IX (742)": (
        "solar_smooth_weather_inputs.parquet",
        "ground_truth_solar.parquet",
        None,
    ),
}


def forecast_path(*, spec: str) -> Path:
    """Return the path of a forecast file named in `SOURCES`."""
    if ":" in spec:
        experiment, relative = spec.split(":", maxsplit=1)
        return _e(f"{int(experiment):05d}") / relative
    return BACKTEST_DIR / spec


def knot_statistics(*, frame: pl.DataFrame, by: list[str], value: str) -> pl.DataFrame:
    """Return J and K at every knot of every trajectory.

    Args:
        frame: Rows with the columns in `by`, `valid_time`, and `value`, one row per half-hour.
        by: The columns that identify one trajectory (one forecast, or one observed series).
        value: The column to measure, already divided by capacity and multiplied by 100.

    Returns:
        One row per knot: the columns in `by`, `valid_time` (the knot's clock time), `J`, `K`, and
        `A`, the absolute change across the knot.
        A knot whose six surrounding half-hours are not all present and consecutive is null.
    """
    x = pl.col(value)

    def at(offset: int) -> pl.Expr:
        """Return `x` at `offset` half-hours from the knot's own half-hour, within a trajectory."""
        return x.shift(-offset).over(by)

    def gap_ok(offset: int) -> pl.Expr:
        """Return whether the half-hour at `offset` is exactly `offset` half-hours away."""
        shifted = pl.col("valid_time").shift(-offset).over(by)
        return (shifted - pl.col("valid_time")).dt.total_minutes() == 30 * offset

    consecutive = gap_ok(-2) & gap_ok(-1) & gap_ok(1) & gap_ok(2) & gap_ok(3)
    change_before = (at(0) - at(-1)).abs()
    change_across = (at(1) - at(0)).abs()
    change_after = (at(2) - at(1)).abs()

    def second(offset: int) -> pl.Expr:
        """Return the absolute second difference at the half-hour `offset` from the knot's own."""
        return (at(offset + 1) - 2 * at(offset) + at(offset - 1)).abs()

    j = change_across - (change_before + change_after) / 2
    k = (second(0) + second(1)) / 2 - (second(-1) + second(2)) / 2
    return (
        frame.sort(*by, "valid_time")
        .with_columns(
            J=pl.when(consecutive).then(j),
            K=pl.when(consecutive).then(k),
            A=pl.when(consecutive).then(change_across),
        )
        .select(
            *by, "valid_time", *(c for c in ("nwp_init_time",) if c in frame.columns), "J", "K", "A"
        )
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


def profile_forecast(
    *, path: Path, output: str | None, band: str, by_dst: bool = False
) -> pl.DataFrame:
    """Return the per-regime, per-clock-time mean J and K of one band of one forecast file.

    Args:
        path: The forecast file.
        output: The `NRA_or_prevailing` value to keep, or None.
        band: The quantile column, such as `q50`.
        by_dst: Also group by `dst`, whether British Summer Time is in force at the knot.

    Returns:
        One row per `regime` (`3h` or `6h`) and `minute` (clock minute of the knot, UTC), and per
        `dst` when `by_dst`: `J`, `K`, `A`, and `n` (knots counted).
    """
    scan = pl.scan_parquet(path)
    names = scan.collect_schema().names()
    if output is not None:
        scan = scan.filter(pl.col("NRA_or_prevailing") == output)
    keys = ["time_series_id", "power_fcst_init_time", "nwp_init_time"]
    if "seed" in names:
        scan = scan.group_by(*keys, "valid_time").agg(pl.col(band).cast(pl.Float64).mean())
    capacity = pl.scan_parquet(BACKTEST_DIR / "series_capacity.parquet").select(
        "time_series_id", scale=pl.col("capacity").cast(pl.Float64)
    )
    frame = (
        scan.filter(pl.col("valid_time") < HEADLINE_END)
        .join(capacity, on="time_series_id", how="inner")
        .select(*keys, "valid_time", v=100 * pl.col(band).cast(pl.Float64) / pl.col("scale"))
        .collect()
    )
    knots = knot_statistics(
        frame=frame, by=["time_series_id", "power_fcst_init_time"], value="v"
    ).drop_nulls(["J", "K"])
    lead = (pl.col("valid_time") - pl.col("nwp_init_time")).dt.total_minutes()
    minute = pl.col("valid_time").dt.hour().cast(pl.Int32) * 60 + pl.col(
        "valid_time"
    ).dt.minute().cast(pl.Int32)
    return (
        knots.with_columns(
            regime=pl.when(lead <= THREE_HOURLY_UNTIL_MINUTES)
            .then(pl.lit("3h"))
            .otherwise(pl.lit("6h")),
            minute=minute,
            dst=DST,
        )
        .group_by("regime", "minute", *(["dst"] if by_dst else []))
        .agg(J=pl.col("J").mean(), K=pl.col("K").mean(), A=pl.col("A").mean(), n=pl.len())
        .sort("regime", "minute", *(["dst"] if by_dst else []))
    )


def profile_observed(*, truth: str, by_dst: bool = False) -> pl.DataFrame:
    """Return the per-clock-time mean J and K of observed (cleaned) power, scaled as forecasts."""
    capacity = pl.scan_parquet(BACKTEST_DIR / "series_capacity.parquet").select(
        "time_series_id", scale=pl.col("capacity").cast(pl.Float64)
    )
    frame = (
        pl.scan_parquet(BACKTEST_DIR / truth)
        .filter(
            (pl.col("valid_time") >= HEADLINE_START)
            & (pl.col("valid_time") < HEADLINE_END)
            & pl.col("power").is_not_null()
            & pl.col("power").is_finite()
        )
        .join(capacity, on="time_series_id", how="inner")
        .select(
            "time_series_id",
            "valid_time",
            v=100 * pl.col("power").cast(pl.Float64) / pl.col("scale"),
        )
        .collect()
    )
    knots = knot_statistics(frame=frame, by=["time_series_id"], value="v").drop_nulls(["J", "K"])
    minute = pl.col("valid_time").dt.hour().cast(pl.Int32) * 60 + pl.col(
        "valid_time"
    ).dt.minute().cast(pl.Int32)
    return (
        knots.with_columns(minute=minute, dst=DST)
        .group_by("minute", *(["dst"] if by_dst else []))
        .agg(J=pl.col("J").mean(), K=pl.col("K").mean(), A=pl.col("A").mean(), n=pl.len())
        .sort("minute", *(["dst"] if by_dst else []))
    )


def summarise(*, profile: pl.DataFrame, regime: str) -> dict[str, float]:
    """Return the mean and the maximum of J and K over each knot class of one regime."""
    step = 180 if regime == "3h" else 360
    classed = profile.with_columns(cls=knot_class(minute=pl.col("minute"), step_minutes=step))
    out: dict[str, float] = {}
    for cls in ("edge", "midpoint", "control"):
        part = classed.filter(pl.col("cls") == cls)
        for stat in ("J", "K"):
            out[f"{stat}_{cls}_mean"] = float(part[stat].mean())  # ty: ignore[invalid-argument-type]
            out[f"{stat}_{cls}_max"] = float(part[stat].max())  # ty: ignore[invalid-argument-type]
    solar_edges = classed.filter(pl.col("minute").is_in(SOLAR_742_EDGES))
    out["J_09_12_15_mean"] = float(solar_edges["J"].mean())  # ty: ignore[invalid-argument-type]
    return out


def excess_over_observed(
    *, profile: pl.DataFrame, observed: pl.DataFrame, regime: str
) -> dict[str, object]:
    """Return, per knot class, the largest forecast-minus-observed J and K and its clock time.

    Args:
        profile: One forecast band's per-clock-time profile in one regime.
        observed: The matching observed-power profile (all clock times).
        regime: `3h` or `6h`.

    Returns:
        `dJ_<class>_max`, `dJ_<class>_at`, `dK_<class>_max`, and `dK_<class>_at` for the edge and
        midpoint classes, and `A_mean`, the forecast's mean absolute half-hour change.
    """
    step = 180 if regime == "3h" else 360
    joined = profile.join(
        observed.select("minute", J_obs="J", K_obs="K"), on="minute", how="inner"
    ).with_columns(
        cls=knot_class(minute=pl.col("minute"), step_minutes=step),
        dJ=pl.col("J") - pl.col("J_obs"),
        dK=pl.col("K") - pl.col("K_obs"),
    )
    out: dict[str, object] = {"A_mean": float(profile["A"].mean())}  # ty: ignore[invalid-argument-type]
    for cls in ("edge", "midpoint"):
        part = joined.filter(pl.col("cls") == cls)
        for stat in ("dJ", "dK"):
            top = part.sort(stat, descending=True).row(0, named=True)
            out[f"{stat}_{cls}_max"] = float(top[stat])
            out[f"{stat}_{cls}_at"] = f"{top['minute'] // 60:02d}:{top['minute'] % 60:02d}"
    return out


def selftest() -> None:
    """Check J and K on sequences with known answers, and raise on any mismatch."""
    t0 = datetime(2026, 1, 1, tzinfo=UTC)
    times = pl.datetime_range(t0, t0 + pl.duration(hours=12), interval="30m", eager=True)
    n = len(times)
    # A step of 1 at the knot 06:00 (between the half-hours ending 06:00 and 06:30).
    step = [0.0 if t <= datetime(2026, 1, 1, 6, tzinfo=UTC) else 1.0 for t in times]
    # A corner at 06:00: flat, then slope 1 per half-hour from the half-hour ending 06:00.
    corner = [max(0.0, float(i) - 12.0) for i in range(n)]
    frame = pl.DataFrame({"s": [0] * n, "valid_time": times, "step": step, "corner": corner})
    six = datetime(2026, 1, 1, 6, tzinfo=UTC)
    s = knot_statistics(frame=frame, by=["s"], value="step").filter(pl.col("valid_time") == six)
    if abs(s["J"].item() - 1.0) > 1e-12:
        raise AssertionError(f"J of a unit step is {s['J'].item()}, expected 1")
    c_all = knot_statistics(frame=frame, by=["s"], value="corner")
    c = c_all.filter(pl.col("valid_time") == six)
    # Second differences: 1 at the half-hour ending 06:00 only; K = (1 + 0)/2 - (0 + 0)/2.
    if abs(c["K"].item() - 0.5) > 1e-12 or abs(c["J"].item() - 0.5) > 1e-12:
        raise AssertionError(f"corner: J {c['J'].item()}, K {c['K'].item()}, expected 0.5 and 0.5")
    later = c_all.filter(pl.col("valid_time") == datetime(2026, 1, 1, 9, tzinfo=UTC))
    if abs(later["J"].item()) > 1e-12 or abs(later["K"].item()) > 1e-12:
        raise AssertionError("a straight line must give J = K = 0")
    print("selftest passed: unit step J=1; corner J=K=0.5; straight line J=K=0")


def main() -> None:
    """Measure every source, print the report, and write the profiles."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    selftest()
    if args.selftest:
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    profiles: list[pl.DataFrame] = []
    observed_by_truth: dict[str, pl.DataFrame] = {}
    for name, (spec, truth, output) in SOURCES.items():
        if truth not in observed_by_truth:
            observed = profile_observed(truth=truth)
            observed_by_truth[truth] = observed
            label = f"Observed ({truth.removeprefix('ground_truth_').removesuffix('.parquet')})"
            profiles.append(
                observed.with_columns(
                    source=pl.lit(label), band=pl.lit("power"), regime=pl.lit("all")
                )
            )
            rows.extend(
                {
                    "source": label,
                    "band": "power",
                    "regime": regime,
                    **summarise(profile=observed, regime=regime),
                }
                for regime in ("3h", "6h")
            )
        for band in BANDS:
            profile = profile_forecast(path=forecast_path(spec=spec), output=output, band=band)
            profiles.append(profile.with_columns(source=pl.lit(name), band=pl.lit(band)))
            for regime in ("3h", "6h"):
                part = profile.filter(pl.col("regime") == regime)
                rows.append(
                    {
                        "source": name,
                        "band": band,
                        "regime": regime,
                        **summarise(profile=part, regime=regime),
                        **excess_over_observed(
                            profile=part, observed=observed_by_truth[truth], regime=regime
                        ),
                    }
                )
        print(f"done: {name}", file=sys.stderr, flush=True)
    day_rows: list[pl.DataFrame] = []
    for name, truth in DEMAND_SOURCES.items():
        spec, _, output = SOURCES[name]
        fc = profile_forecast(
            path=forecast_path(spec=spec), output=output, band="q50", by_dst=True
        ).filter(pl.col("regime") == "3h")
        ob = profile_observed(truth=truth, by_dst=True)
        day_rows.append(
            fc.join(ob.select("minute", "dst", J_obs="J"), on=["minute", "dst"], how="inner")
            .filter(pl.col("minute").is_in(DAY_BOUNDARY_MINUTES))
            .select(
                source=pl.lit(name),
                dst="dst",
                knot_utc=pl.format(
                    "{}:{}",
                    (pl.col("minute") // 60).cast(pl.String).str.zfill(2),
                    (pl.col("minute") % 60).cast(pl.String).str.zfill(2),
                ),
                J_q50="J",
                J_observed="J_obs",
            )
        )
    day_boundary = pl.concat(day_rows)
    day_boundary.write_csv(OUT_DIR / "day_boundary.csv")
    summary = pl.DataFrame(rows)
    summary.write_csv(OUT_DIR / "kink_summary.csv")
    pl.concat(profiles, how="diagonal").write_csv(OUT_DIR / "kink_profiles.csv")
    with pl.Config(tbl_rows=200, tbl_cols=20, tbl_width_chars=250, float_precision=3):
        print(
            "\n## Step excess J of q50 around midnight, 3-hourly regime, by season"
            " (points of capacity; pre-plan descriptive; dst true = British Summer Time)"
        )
        print(day_boundary.sort("source", "dst", "knot_utc"))
        for regime in ("3h", "6h"):
            print(f"\n## Regime {regime} (points of capacity; pre-plan descriptive)")
            print(
                summary.filter(pl.col("regime") == regime).select(
                    "source",
                    "band",
                    "J_edge_mean",
                    "J_edge_max",
                    "J_control_mean",
                    "K_edge_mean",
                    "K_midpoint_mean",
                    "K_control_mean",
                    "J_09_12_15_mean",
                )
            )
        for regime in ("3h", "6h"):
            print(
                f"\n## Regime {regime}: largest forecast-minus-observed excess at one clock time"
                " (points of capacity; pre-plan descriptive)"
            )
            print(
                summary.filter((pl.col("regime") == regime) & (pl.col("band") != "power")).select(
                    "source",
                    "band",
                    "A_mean",
                    "dJ_edge_max",
                    "dJ_edge_at",
                    "dK_edge_max",
                    "dK_edge_at",
                    "dJ_midpoint_max",
                    "dK_midpoint_max",
                    "dK_midpoint_at",
                )
            )


if __name__ == "__main__":
    main()
