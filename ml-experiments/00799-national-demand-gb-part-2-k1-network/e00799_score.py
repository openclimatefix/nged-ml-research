"""Experiment 799: score the chains against experiment 793's benchmarks, one fold at a time.

A scored national row is one hour that experiment 793 scores (`benchmarks/national_<origin>.parquet`
rows with `scored` true at the headline origin and a target), in a development month. The scorer
reads the chains of one test month at a time, turns each chain's forecasts into per-row losses, and
keeps only those losses, so its memory grows with the row count and not with the chains' files.
Every system must forecast every scored row of the months it is scored on: a missing chain or a
missing row stops the scorer. A GSP group's scored rows are the same hours where the group's SF
value exists.

Each row's losses are the absolute error of the median (`ae`, MW), the absolute percentage error,
the signed error (actual minus median), the 11-quantile score (the mean of the pinball losses at
the 11 levels, `qs_11q`, MW), and the pinball loss and coverage at the levels 0.01, 0.05, 0.95, and
0.99. The benchmarks (`gk`, `g`, `neso`, `neso_debiased`, `last_week`, `climatology`) are medians
only. `gk` and `g` come from experiment 793's `fits/gam_<origin>.parquet`, and the others from its
`benchmarks/national_<origin>.parquet`; `BENCHMARK_COLUMNS` names the columns.

**`K1-L` is computed here and fitted nowhere.** `level_following` subtracts from each K1 forecast
(every quantile) K1's mean error, forecast minus actual, at the same local hour over the 28 days
ending 2 days before the target day. Each day's error is that of whichever fold forecast the day,
so the first 28 days of a fold use the previous fold's network, which is what a monthly refit
would have. A target hour with fewer than 14 days of errors keeps K1's forecast. The scorer needs
the previous month's chains, so `K1-L` exists only on consecutive months, and stage B's December
2022 fold supplies January 2023's window.

Modes (`--mode`):

- `screen`: the four screen months, interim. The futility gate (`futility_gate`) advances unless
  K1's mean MAE over the screen months exceeds `gk`'s over the same months, or more than 5% of
  stage A's chains failed. Writes `scores/screen.json`.
- `controls`: each control (seed 0) against K1 (seed 0) on the screen months, interim, with 95%
  intervals resampling ISO weeks, on national and regional MAE. A control that moves the MAE by
  more than 5% either way triggers an audit (`audit_trigger`).
- `final`: every development month. The seven planned contrasts `CONTRASTS` at 99.29%
  (Bonferroni across 7), each from 20,000 resamples of whole target months
  (`studies.bootstrap.bootstrap_difference_at_level`) with a t interval at the same level over the
  monthly mean differences, and the two sensitivity resamplings (months within season, moving
  blocks of 3 months) and the 09:30 UTC reference of experiment 793 beside the contrast where one
  exists. C1 sets the verdict; the others carry the decisions of the plan.

The verdict: `supported` if C1's bootstrap and t upper bounds are both below zero; `refuted` if
the plain contrast's bootstrap and t lower bounds are both above zero; `small gain` if C1 is not
supported but the plain contrast's bootstrap and t upper bounds are both below zero; otherwise
`inconclusive`. A contrast with threshold zero is `supported`, `refuted`, or `inconclusive` by the
same bounds on the plain difference.

`--smoke` scores the held-out validation rows of the smoke chains instead, never reads a chain's
test rows, and only counts the benchmark rows.
"""

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np
import polars as pl
from e00799_gate import (
    EXIT_GATE,
    add_common_arguments,
    chain_dir,
    check_months,
    failure_path,
    foreign_chains,
    gate_or_smoke,
    write_atomic,
)
from e00799_settings import (
    C1_FACTOR,
    CONTRAST_LEVEL,
    CONTROL_ARMS,
    DECEMBER_2022,
    LEVEL_FOLLOWING_ARM,
    LEVEL_GAP_DAYS,
    LEVEL_WINDOW_DAYS,
    N_RESAMPLES,
    NATIONAL_SERIES_ID,
    NO_HISTORY_ARM,
    QUANTILE_LEVELS,
    SCREEN_FAILED_CHAIN_SHARE,
    SCREEN_GK_MAE_MW,
    SECONDARY_LEVEL,
    SETTINGS_BY_NAME,
    TAIL_LEVELS,
    RunSettings,
    plan_jobs,
)
from e00799_world import source_dir
from scipy import stats
from studies.bootstrap import bootstrap_difference_at_level

ModeType = Literal["screen", "controls", "final"]
MODES: Final[tuple[ModeType, ...]] = ("screen", "controls", "final")
QUANTILE_COLUMNS: Final[tuple[str, ...]] = tuple(
    f"q{round(level * 100):02d}" for level in QUANTILE_LEVELS
)
MEDIAN_COLUMN: Final[str] = "q50"
BENCHMARK_SEED: Final[int] = -1
"""The seed of a benchmark row; a contrast repeats it once per seed of the arm it meets."""
BENCHMARK_COLUMNS: Final[dict[str, str]] = {
    "gk": "gk",
    "g": "g",
    "neso": "neso",
    "neso_debiased": "neso_debiased",
    "last_week": "last_week",
    "climatology": "climatology",
}
"""Benchmark system mapped to its column in experiment 793's stored forecasts."""
GAM_BENCHMARKS: Final[frozenset[str]] = frozenset({"gk", "g"})
"""The benchmarks stored in `fits/gam_<origin>.parquet`; the others are in the benchmark file."""
AUDIT_SHARE: Final[float] = 0.05
MIN_LEVEL_VALUES: Final[int] = 14
"""`K1-L` needs at least this many days of errors at a local hour."""
DECILES: Final[int] = 10
COLD_SHARE: Final[float] = 0.1
SUNNY_SHARE: Final[float] = 0.1
SUMMER_MONTHS: Final[tuple[int, ...]] = (6, 7, 8)
MIDDAY_LOCAL_HOURS: Final[tuple[int, ...]] = (11, 12, 13)
BLOCK_MONTHS: Final[int] = 3
CHRISTMAS: Final[tuple[tuple[int, int], tuple[int, int]]] = ((12, 24), (1, 1))
SEASONS: Final[dict[str, tuple[int, ...]]] = {
    "winter": (12, 1, 2),
    "spring": (3, 4, 5),
    "summer": (6, 7, 8),
    "autumn": (9, 10, 11),
}
SENSITIVITY_SEED: Final[int] = 799


@dataclass(frozen=True)
class Contrast:
    """One planned contrast of the plan.

    Attributes:
        name: `C1` to `C7`.
        treatment: The treatment system.
        reference: The reference system.
        origin: The origin whose rows the contrast reads.
        factor: The reference's loss is multiplied by this (C1's 0.98).
        sensitivity_reference: The reference of the 09:30 UTC sensitivity row, or None.
        needs: What the contrast reads that this code cannot produce yet, or None.
    """

    name: str
    treatment: str
    reference: str
    origin: str
    factor: float = 1.0
    sensitivity_reference: str | None = None
    needs: str | None = None


CONTRASTS: Final[tuple[Contrast, ...]] = (
    Contrast(name="C1", treatment="k1", reference="gk", origin="09utc", factor=C1_FACTOR),
    Contrast(
        name="C2",
        treatment="k1",
        reference="neso",
        origin="09utc",
        sensitivity_reference="neso_0930",
    ),
    Contrast(name="C3", treatment="k1", reference="neso_debiased", origin="09utc"),
    Contrast(name="C4", treatment="k1-12", reference="neso", origin="12utc"),
    Contrast(
        name="C5",
        treatment="k1-p",
        reference="k1",
        origin="09utc",
        needs="the K1-P chains (stage D1)",
    ),
    Contrast(name="C6", treatment=LEVEL_FOLLOWING_ARM, reference="k1", origin="09utc"),
    Contrast(
        name="C7",
        treatment="k1-p01",
        reference="k1-p",
        origin="09utc",
        needs="the K1-P and K1-P01 chains (stages D1 and D2)",
    ),
)
"""The seven planned contrasts. `C5` and `C7` wait for the pre-trained arms."""
PLAIN_CONTRAST: Final[Contrast] = Contrast(
    name="plain_k1_vs_gk", treatment="k1", reference="gk", origin="09utc"
)
"""K1 against `gk` with no threshold, which C1's verdict rule reads."""


# ---------------------------------------------------------------------------------------------
# The futility gate
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FutilityResult:
    """The outcome of stage A's futility gate.

    Attributes:
        advance: Whether stage B may start.
        reasons: Why not, empty where `advance` is true.
        k1_mae_mw: K1's mean MAE over the screen months, MW.
        gk_mae_mw: `gk`'s mean MAE over the same months, MW.
        failed_share: The share of stage A's chains that failed or did not finish.
    """

    advance: bool
    reasons: tuple[str, ...]
    k1_mae_mw: float
    gk_mae_mw: float
    failed_share: float


def futility_gate(
    *, k1_mae_mw: float, gk_mae_mw: float, failed_chains: int, total_chains: int
) -> FutilityResult:
    """Decide whether the part advances: K1 must not be worse than `gk`, and few chains may fail.

    The gate stops a part whose network is far off before it spends the full-window budget. It
    stops when K1's mean MAE over the screen months exceeds `gk`'s over the same months (986 MW
    when the plan was written), or when more than 5% of stage A's chains failed.

    Args:
        k1_mae_mw: K1's mean MAE over the screen months, MW.
        gk_mae_mw: `gk`'s mean MAE over the same months, MW.
        failed_chains: Stage A's chains that failed or did not finish.
        total_chains: Stage A's chains.

    Returns:
        The result.
    """
    share = failed_chains / total_chains if total_chains else 1.0
    reasons = []
    if k1_mae_mw > gk_mae_mw:
        reasons.append(
            f"K1's screen MAE {k1_mae_mw:.1f} MW exceeds GK's {gk_mae_mw:.1f} MW "
            "over the same months"
        )
    if share > SCREEN_FAILED_CHAIN_SHARE:
        reasons.append(
            f"{failed_chains} of {total_chains} chains failed ({share:.1%}, above "
            f"{SCREEN_FAILED_CHAIN_SHARE:.0%})"
        )
    return FutilityResult(
        advance=not reasons,
        reasons=tuple(reasons),
        k1_mae_mw=k1_mae_mw,
        gk_mae_mw=gk_mae_mw,
        failed_share=share,
    )


# ---------------------------------------------------------------------------------------------
# Rows and losses
# ---------------------------------------------------------------------------------------------


def month_of(*, local_date: pl.Expr) -> pl.Expr:
    """Return the `YYYY-MM` month of a local date."""
    return local_date.dt.strftime("%Y-%m")


def slice_columns(*, source: Path) -> pl.DataFrame:
    """Return, per local date, the columns the slices read, from experiment 793's tables.

    Args:
        source: Experiment 793's data folder.

    Returns:
        Columns `local_date`, `daily_temperature_c` (the mean hourly ERA5 temperature of the local
        day), `midday_ssrd_w_m2` (the mean ERA5 short-wave radiation over `MIDDAY_LOCAL_HOURS`),
        and `public_holiday`.
    """
    tables = source / "tables"
    national = pl.read_parquet(
        tables / "national_hourly.parquet", columns=["time", "local_date", "local_hour"]
    )
    era5 = national.join(pl.read_parquet(tables / "era5_national.parquet"), on="time", how="inner")
    daily = era5.group_by("local_date").agg(
        daily_temperature_c=pl.col("t2m_c").mean(),
        midday_ssrd_w_m2=pl.col("ssrd_w_m2")
        .filter(pl.col("local_hour").is_in(MIDDAY_LOCAL_HOURS))
        .mean(),
    )
    calendar = pl.read_parquet(tables / "calendar_daily.parquet").select(
        "local_date", "public_holiday"
    )
    return daily.join(calendar, on="local_date", how="full", coalesce=True)


def scored_national_rows(*, source: Path, origin: str, months: list[str]) -> pl.DataFrame:
    """Return the scored national hours of one origin, with the benchmarks and the slice columns.

    Args:
        source: Experiment 793's data folder.
        origin: The origin (`09utc` or `12utc`).
        months: The development months scored.

    Returns:
        One row per scored hour: `time`, `local_date`, `local_hour`, `month`, `actual_mw`, one
        column per benchmark, `neso_0930` (at the headline origin), and the slice columns.

    Raises:
        ValueError: If a benchmark misses a scored row.
    """
    bench = pl.read_parquet(source / "benchmarks" / f"national_{origin}.parquet")
    headline = pl.read_parquet(
        source / "benchmarks" / "national_09utc.parquet", columns=["time", "scored"]
    ).rename({"scored": "scored_headline"})
    gam = pl.read_parquet(source / "fits" / f"gam_{origin}.parquet").select("time", "g", "gk")
    rows = (
        bench.join(headline, on="time", how="left")
        .filter(
            pl.col("scored_headline")
            & pl.col("target").is_not_null()
            & pl.col("fold_month").is_in(months)
        )
        .join(gam, on="time", how="left")
    )
    missing = {
        system: rows[column].null_count()
        for system, column in BENCHMARK_COLUMNS.items()
        if rows[column].null_count()
    }
    if missing:
        msg = f"{origin}: scored rows lack a benchmark forecast, per system: {missing}"
        raise ValueError(msg)
    extra = ["neso_0930"] if "neso_0930" in rows.columns else []
    return (
        rows.select(
            "time",
            "local_date",
            "local_hour",
            "fold_month",
            "target",
            *BENCHMARK_COLUMNS.values(),
            *extra,
        )
        .rename({"fold_month": "month", "target": "actual_mw"})
        .join(slice_columns(source=source), on="local_date", how="left")
        .with_columns(utc_hour=pl.col("time").dt.hour())
        .sort("time")
    )


def median_losses(*, median: pl.Expr) -> dict[str, pl.Expr]:
    """Return the expressions of the median's absolute, percentage, and signed errors."""
    y = pl.col("actual_mw")
    return {"ae": (median - y).abs(), "ape": (median - y).abs() / y * 100, "error": y - median}


def quantile_losses(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Add the per-row losses of a frame with `actual_mw` and the 11 quantile columns.

    Args:
        frame: Rows with `actual_mw` and `QUANTILE_COLUMNS`.

    Returns:
        The frame with `ae`, `ape`, `error`, `qs_11q`, and `pinball_<q>` and `cover_<q>` per tail.
    """
    y = pl.col("actual_mw")
    pinballs = {
        column: pl.max_horizontal(level * (y - pl.col(column)), (level - 1) * (y - pl.col(column)))
        for level, column in zip(QUANTILE_LEVELS, QUANTILE_COLUMNS, strict=True)
    }
    tails = {level: QUANTILE_COLUMNS[QUANTILE_LEVELS.index(level)] for level in TAIL_LEVELS}
    return frame.with_columns(
        qs_11q=pl.mean_horizontal(*pinballs.values()),
        **{f"pinball_{column}": pinballs[column] for column in tails.values()},
        **{f"cover_{column}": (y <= pl.col(column)).cast(pl.Float64) for column in tails.values()},
    ).with_columns(**median_losses(median=pl.col(MEDIAN_COLUMN)))


def read_chain(
    *,
    settings: RunSettings,
    root: Path,
    arm: str,
    month: str,
    seed: int,
    kind: Literal["test", "val"],
) -> pl.DataFrame:
    """Read one chain's forecasts of one row kind, every series.

    Args:
        settings: The run settings.
        root: The output folder holding `chains/`.
        arm: The arm.
        month: The fold's test month.
        seed: The seed.
        kind: `test` or `val`.

    Returns:
        Columns `series_id`, `time`, `local_date`, `target_mw`, and the 11 quantiles.

    Raises:
        FileNotFoundError: If the chain has not finished.
    """
    del settings
    folder = chain_dir(root=root, arm=arm, month=month, seed=seed)
    if not (folder / "done.json").exists():
        msg = f"chain {folder} has not finished"
        raise FileNotFoundError(msg)
    return (
        pl.scan_parquet(folder / "predictions.parquet")
        .filter(pl.col("row_kind") == kind)
        .select("series_id", "time", "local_date", "target_mw", *QUANTILE_COLUMNS)
        .collect()
    )


def national_chain_losses(
    *,
    settings: RunSettings,
    root: Path,
    arm: str,
    month: str,
    seed: int,
    kind: Literal["test", "val"],
    rows: pl.DataFrame,
    forecasts: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Return one chain's national forecasts of one kind on the scored rows, with their losses.

    Args:
        settings: The run settings.
        root: The output folder holding `chains/`.
        arm: The arm.
        month: The fold's test month.
        seed: The seed.
        kind: `test` (the scored hours of the month) or `val` (the last step's held-out rows).
        rows: The output of `scored_national_rows` for the arm's origin.
        forecasts: The national forecasts, if the caller has them (`K1-L`'s adjusted forecasts).

    Returns:
        Columns `origin`, `system`, `seed`, `time`, `local_date`, `month`, `actual_mw`, the
        quantiles, the slice columns, and the losses.

    Raises:
        RuntimeError: If a test chain misses a scored hour of its month.
    """
    national = forecasts
    if national is None:
        national = read_chain(
            settings=settings, root=root, arm=arm, month=month, seed=seed, kind=kind
        )
    national = national.filter(pl.col("series_id") == NATIONAL_SERIES_ID).select(
        "time", *QUANTILE_COLUMNS
    )
    base = rows.filter(pl.col("month") == month) if kind == "test" else rows
    if kind == "test":
        joined = base.join(national, on="time", how="left")
        missing = joined[MEDIAN_COLUMN].null_count()
        if missing:
            msg = f"chain {arm} {month} s{seed} misses {missing} scored hours of {month}"
            raise RuntimeError(msg)
    else:
        joined = base.join(national, on="time", how="inner")
    origin = settings.arm(name=arm).origin if arm != LEVEL_FOLLOWING_ARM else "09utc"
    return quantile_losses(frame=joined.drop(*BENCHMARK_COLUMNS.values())).with_columns(
        origin=pl.lit(origin), system=pl.lit(arm), seed=pl.lit(seed)
    )


def regional_chain_losses(
    *,
    settings: RunSettings,
    root: Path,
    arm: str,
    month: str,
    seed: int,
    scored_hours: pl.DataFrame,
    sf: pl.DataFrame,
) -> pl.DataFrame:
    """Return one chain's GSP-group forecasts of the scored hours where SF exists, with losses.

    Args:
        settings: The run settings.
        root: The output folder holding `chains/`.
        arm: The arm.
        month: The fold's test month.
        seed: The seed.
        scored_hours: Columns `time` and `month` of the scored national hours.
        sf: Experiment 793's `regional_hourly.parquet` as `series_id`, `time`, `actual_mw`.

    Returns:
        One row per group and scored hour with losses.
    """
    forecasts = read_chain(
        settings=settings, root=root, arm=arm, month=month, seed=seed, kind="test"
    ).filter(pl.col("series_id") != NATIONAL_SERIES_ID)
    hours = scored_hours.filter(pl.col("month") == month).select("time", "month")
    joined = (
        forecasts.drop("target_mw")
        .join(hours, on="time", how="inner")
        .join(sf, on=["series_id", "time"], how="inner")
    )
    return quantile_losses(frame=joined).with_columns(system=pl.lit(arm), seed=pl.lit(seed))


def benchmark_losses(*, rows: pl.DataFrame, origin: str, systems: list[str]) -> pl.DataFrame:
    """Return every benchmark's scored rows of one origin with their median losses.

    Args:
        rows: The output of `scored_national_rows`.
        origin: The origin.
        systems: The benchmark systems wanted.

    Returns:
        The rows in `national_chain_losses`' layout, with `seed` set to `BENCHMARK_SEED`.
    """
    frames = []
    for system in systems:
        column = BENCHMARK_COLUMNS[system]
        frames.append(
            rows.with_columns(
                **median_losses(median=pl.col(column)),
                origin=pl.lit(origin),
                system=pl.lit(system),
                seed=pl.lit(BENCHMARK_SEED),
            ).drop(*BENCHMARK_COLUMNS.values(), strict=False)
        )
    return pl.concat(frames, how="diagonal_relaxed")


def level_following(*, current: pl.DataFrame, previous: pl.DataFrame | None) -> pl.DataFrame:
    """Return `K1-L`'s forecasts of one seed and one month: K1 minus its recent mean error.

    The bias of a target hour is the mean of forecast minus actual over the same local hour on the
    `LEVEL_WINDOW_DAYS` local days ending `LEVEL_GAP_DAYS` days before the target day, each day's
    error taken from whichever fold forecast that day. Every quantile is shifted by the bias. A
    target hour with fewer than `MIN_LEVEL_VALUES` days keeps K1's forecast.

    Args:
        current: K1's national forecasts of the month: `time`, `local_date`, `target_mw`, and the
            quantiles.
        previous: K1's national forecasts of the previous month, same columns, or None.

    Returns:
        The current month's rows with every quantile column shifted, and `level_values` (the
        number of days that formed the bias).
    """
    history = pl.concat([frame for frame in (previous, current) if frame is not None])
    errors = history.select(
        "time",
        pl.col("time")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone("Europe/London")
        .dt.hour()
        .alias("hour"),
        "local_date",
        error=pl.col(MEDIAN_COLUMN) - pl.col("target_mw"),
    ).drop_nulls("error")
    target = current.select(
        "time",
        "local_date",
        pl.col("time")
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone("Europe/London")
        .dt.hour()
        .alias("hour"),
    )
    offsets = pl.DataFrame({"offset": range(LEVEL_GAP_DAYS, LEVEL_GAP_DAYS + LEVEL_WINDOW_DAYS)})
    window = (
        target.join(offsets, how="cross")
        .with_columns(window_date=pl.col("local_date") - pl.duration(days=pl.col("offset")))
        .join(
            errors.select("hour", window_date="local_date", window_error="error"),
            on=["hour", "window_date"],
            how="inner",
        )
        .group_by("time")
        .agg(bias=pl.col("window_error").mean(), level_values=pl.len())
    )
    shifted = current.join(window, on="time", how="left").with_columns(
        bias=pl.when(pl.col("level_values") >= MIN_LEVEL_VALUES).then(pl.col("bias")).otherwise(0.0)
    )
    return shifted.with_columns(
        *[(pl.col(column) - pl.col("bias")).alias(column) for column in QUANTILE_COLUMNS]
    ).drop("bias")


def gather(
    *,
    settings: RunSettings,
    root: Path,
    arms_seeds: dict[str, tuple[int, ...]],
    months: list[str],
    source: Path,
    benchmark_systems: list[str],
    level_following_arm: bool = False,
    regional: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Read the chains one month at a time, keep their losses, and add the benchmarks.

    Args:
        settings: The run settings.
        root: The output folder.
        arms_seeds: Each arm mapped to its seeds.
        months: The test months, in order.
        source: Experiment 793's data folder.
        benchmark_systems: The benchmarks to add at every origin the arms use.
        level_following_arm: Whether to add `K1-L` (it needs `k1`'s chains of the previous month
            of each month, and so consecutive months).
        regional: Whether to read the GSP groups' forecasts too.

    Returns:
        The national per-row losses of every system, and the GSP-group per-row losses (empty
        without `regional`).
    """
    origins = sorted({settings.arm(name=arm).origin for arm in arms_seeds})
    rows_by_origin = {
        origin: scored_national_rows(source=source, origin=origin, months=months)
        for origin in origins
    }
    sf = (
        pl.read_parquet(source / "tables" / "regional_hourly.parquet")
        .select(series_id="gsp_group", time="time", actual_mw="sf_mw")
        .drop_nulls("actual_mw")
    )
    national_frames: list[pl.DataFrame] = []
    regional_frames: list[pl.DataFrame] = []
    previous: dict[int, pl.DataFrame] = {}
    if level_following_arm:
        assert_consecutive_months(first_before=DECEMBER_2022, months=months)
        previous |= december_2022_forecasts(settings=settings, root=root)
    for month in months:
        for arm, seeds in arms_seeds.items():
            rows = rows_by_origin[settings.arm(name=arm).origin]
            for seed in seeds:
                national_frames.append(
                    national_chain_losses(
                        settings=settings,
                        root=root,
                        arm=arm,
                        month=month,
                        seed=seed,
                        kind="test",
                        rows=rows,
                    )
                )
                if regional:
                    regional_frames.append(
                        regional_chain_losses(
                            settings=settings,
                            root=root,
                            arm=arm,
                            month=month,
                            seed=seed,
                            scored_hours=rows,
                            sf=sf,
                        )
                    )
        if level_following_arm:
            national_frames.extend(
                _level_following_month(
                    settings=settings,
                    root=root,
                    month=month,
                    seed=seed,
                    rows=rows_by_origin["09utc"],
                    previous=previous,
                )
                for seed in arms_seeds["k1"]
            )
        print(f"Read the chains of {month}.", flush=True)
    if benchmark_systems:
        national_frames.extend(
            benchmark_losses(rows=rows_by_origin[origin], origin=origin, systems=benchmark_systems)
            for origin in origins
        )
    national = pl.concat(national_frames, how="diagonal_relaxed").with_columns(
        iso_week=pl.col("local_date").dt.strftime("%G-W%V")
    )
    regional_losses = (
        pl.concat(regional_frames, how="diagonal_relaxed") if regional_frames else pl.DataFrame()
    )
    return national, regional_losses


def assert_consecutive_months(*, first_before: str, months: list[str]) -> None:
    """Raise unless the months follow `first_before` one after the other.

    Args:
        first_before: The month before the first of `months`.
        months: The months, as `YYYY-MM`.

    Raises:
        ValueError: If a month is not the one after its predecessor.
    """
    previous = first_before
    for month in months:
        year, number = (int(part) for part in previous.split("-"))
        following = f"{year + number // 12}-{number % 12 + 1:02d}"
        if month != following:
            msg = f"K1-L needs consecutive months: {month} follows {previous}, not {following}"
            raise ValueError(msg)
        previous = month


def december_2022_forecasts(*, settings: RunSettings, root: Path) -> dict[int, pl.DataFrame]:
    """Return K1's national forecasts of December 2022 by seed, which seed `K1-L`'s first window.

    Args:
        settings: The run settings.
        root: The output folder.

    Returns:
        Seed mapped to the forecasts.

    Raises:
        FileNotFoundError: If a seed's December 2022 chain has not finished, because `K1-L` would
            then keep K1's forecast over the first window of January 2023.
    """
    found: dict[int, pl.DataFrame] = {}
    for seed in settings.seeds:
        folder = chain_dir(root=root, arm="k1", month=DECEMBER_2022, seed=seed)
        if not (folder / "done.json").exists():
            msg = f"K1-L needs the December 2022 chain {folder}, which has not finished"
            raise FileNotFoundError(msg)
        found[seed] = (
            read_chain(
                settings=settings,
                root=root,
                arm="k1",
                month=DECEMBER_2022,
                seed=seed,
                kind="test",
            )
            .filter(pl.col("series_id") == NATIONAL_SERIES_ID)
            .drop("series_id")
        )
    return found


def _level_following_month(
    *,
    settings: RunSettings,
    root: Path,
    month: str,
    seed: int,
    rows: pl.DataFrame,
    previous: dict[int, pl.DataFrame],
) -> pl.DataFrame:
    """Return `K1-L`'s losses of one month and seed, and remember the month for the next one.

    Args:
        settings: The run settings.
        root: The output folder.
        month: The test month.
        seed: The seed.
        rows: The scored national rows of the headline origin.
        previous: The previous month's national forecasts of K1 by seed, updated in place.

    Returns:
        `K1-L`'s per-row losses on the scored rows of the month.
    """
    current = (
        read_chain(settings=settings, root=root, arm="k1", month=month, seed=seed, kind="test")
        .filter(pl.col("series_id") == NATIONAL_SERIES_ID)
        .drop("series_id")
    )
    adjusted = level_following(current=current, previous=previous.get(seed))
    previous[seed] = current
    return national_chain_losses(
        settings=settings,
        root=root,
        arm=LEVEL_FOLLOWING_ARM,
        month=month,
        seed=seed,
        kind="test",
        rows=rows,
        forecasts=adjusted.with_columns(series_id=pl.lit(NATIONAL_SERIES_ID)),
    )


# ---------------------------------------------------------------------------------------------
# Metrics and slices
# ---------------------------------------------------------------------------------------------


def metrics(*, rows: pl.DataFrame, by: tuple[str, ...] = ("origin", "system")) -> pl.DataFrame:
    """Return each system's MAE, MAPE, normalised MAE, mean error, 11-quantile score, and tails."""
    tails = [QUANTILE_COLUMNS[QUANTILE_LEVELS.index(level)] for level in TAIL_LEVELS]
    quantile_aggs = (
        {
            "qs_11q_mw": pl.col("qs_11q").mean(),
            **{f"pinball_{column}_mw": pl.col(f"pinball_{column}").mean() for column in tails},
            **{f"coverage_{column}": pl.col(f"cover_{column}").mean() for column in tails},
        }
        if "qs_11q" in rows.columns
        else {}
    )
    return (
        rows.group_by(*by)
        .agg(
            hours=pl.col("time").n_unique(),
            seeds=pl.col("seed").n_unique(),
            mae_mw=pl.col("ae").mean(),
            mape_pct=pl.col("ape").mean(),
            nmae_pct=pl.col("ae").mean() / pl.col("actual_mw").mean() * 100,
            mean_error_mw=pl.col("error").mean(),
            **quantile_aggs,
        )
        .sort(*by)
    )


def slice_masks(*, rows: pl.DataFrame) -> dict[str, pl.Expr]:
    """Return each slice's row filter, from the series plan.

    The slices are all hours, each season, the coldest tenth of target days, days below 0 degrees
    Celsius, winter weekdays, bank holidays, the Christmas period, the evening peak, and the
    sunniest tenth of summer middays. The Triad-avoidance and Demand Flexibility Service day slices
    wait for the day lists that experiment 793 does not store.

    Args:
        rows: The scored rows, with the slice columns of `scored_national_rows`.

    Returns:
        Slice name mapped to a boolean expression.
    """
    days = rows.select("local_date", "daily_temperature_c").unique()
    cold_limit = days["daily_temperature_c"].drop_nulls().quantile(COLD_SHARE)
    month = pl.col("local_date").dt.month()
    day = pl.col("local_date").dt.day()
    (first_month, first_day), (last_month, last_day) = CHRISTMAS
    summer = rows.filter(pl.col("local_date").dt.month().is_in(SUMMER_MONTHS))
    middays = (
        summer.filter(pl.col("local_hour").is_in(MIDDAY_LOCAL_HOURS))
        .select("local_date", "midday_ssrd_w_m2")
        .unique()
        .drop_nulls()
    )
    sunny = middays["midday_ssrd_w_m2"].quantile(1.0 - SUNNY_SHARE)
    masks: dict[str, pl.Expr] = {"all": pl.col("local_date").is_not_null()}
    masks |= {season: month.is_in(months) for season, months in SEASONS.items()}
    masks |= {
        "coldest_tenth_of_days": pl.col("daily_temperature_c") <= (cold_limit or np.nan),
        "below_0c": pl.col("daily_temperature_c") < 0.0,
        "winter_weekdays": month.is_in((12, 1, 2))
        & (pl.col("local_date").dt.weekday() <= 5)
        & ~pl.col("public_holiday").fill_null(value=False),
        "bank_holidays": pl.col("public_holiday").fill_null(value=False),
        "christmas": ((month == first_month) & (day >= first_day))
        | ((month == last_month) & (day <= last_day)),
        "evening_peak": pl.col("local_hour") == 17,
        "sunniest_tenth_of_summer_middays": month.is_in(SUMMER_MONTHS)
        & pl.col("local_hour").is_in(MIDDAY_LOCAL_HOURS)
        & (pl.col("midday_ssrd_w_m2") >= (sunny or np.inf)),
    }
    return masks


def slice_table(*, losses: pl.DataFrame) -> pl.DataFrame:
    """Return `metrics` of every non-empty slice."""
    frames = [
        metrics(rows=part).with_columns(slice=pl.lit(name))
        for name, mask in slice_masks(rows=losses).items()
        if (part := losses.filter(mask.fill_null(value=False))).height
    ]
    return pl.concat(frames, how="diagonal_relaxed")


def temperature_deciles(*, losses: pl.DataFrame) -> pl.DataFrame:
    """Return each system's MAE and mean error by decile of the daily national temperature."""
    days = (
        losses.select("local_date", "daily_temperature_c")
        .unique()
        .drop_nulls()
        .sort("daily_temperature_c")
        .with_columns(decile=(pl.int_range(pl.len()) * DECILES // pl.len() + 1).cast(pl.Int8))
    )
    return (
        losses.join(days.select("local_date", "decile"), on="local_date", how="inner")
        .group_by("origin", "system", "decile")
        .agg(
            days=pl.col("local_date").n_unique(),
            temperature_low_c=pl.col("daily_temperature_c").min(),
            temperature_high_c=pl.col("daily_temperature_c").max(),
            mae_mw=pl.col("ae").mean(),
            mean_error_mw=pl.col("error").mean(),
        )
        .sort("origin", "system", "decile")
    )


def regional_table(*, losses: pl.DataFrame) -> pl.DataFrame:
    """Return each system's MAE, MAPE, and mean error per GSP group on the scored rows."""
    return (
        losses.group_by("system", "series_id")
        .agg(
            hours=pl.col("time").n_unique(),
            mae_mw=pl.col("ae").mean(),
            mape_pct=pl.col("ape").mean(),
            nmae_pct=pl.col("ae").mean() / pl.col("actual_mw").mean() * 100,
            mean_error_mw=pl.col("error").mean(),
            qs_11q_mw=pl.col("qs_11q").mean(),
        )
        .sort("system", "series_id")
    )


# ---------------------------------------------------------------------------------------------
# Contrasts
# ---------------------------------------------------------------------------------------------


def pair_frame(
    *,
    losses: pl.DataFrame,
    origin: str,
    treatment: str,
    reference: str,
    metric: str,
    block: str,
    reference_factor: float = 1.0,
) -> pl.DataFrame:
    """Return the two systems' rows in `studies.bootstrap`'s layout, benchmarks repeated per seed.

    Args:
        losses: The per-row losses.
        origin: The origin.
        treatment: The treatment system.
        reference: The reference system.
        metric: The loss column.
        block: The column resampled as a block (`month` or `iso_week`).
        reference_factor: The reference's loss is multiplied by this (C1's 0.98).

    Returns:
        Columns `arm` (`treatment` or `reference`), `site`, `time`, `seed`, `month`, and `loss`.
    """
    scoped = losses.filter(pl.col("origin") == origin)
    sides = {
        "treatment": scoped.filter(pl.col("system") == treatment),
        "reference": scoped.filter(pl.col("system") == reference).with_columns(
            pl.col(metric) * reference_factor
        ),
    }
    seeds = sorted(
        {seed for side in sides.values() for seed in side["seed"].unique().to_list()}
        - {BENCHMARK_SEED}
    ) or [0]
    frames = []
    for name, side in sides.items():
        repeated = (
            pl.concat([side.with_columns(seed=pl.lit(seed)) for seed in seeds])
            if side["seed"].unique().to_list() == [BENCHMARK_SEED]
            else side
        )
        frames.append(
            repeated.select(
                arm=pl.lit(name),
                site=pl.lit("national"),
                time="time",
                seed=pl.col("seed").cast(pl.Int64),
                month=pl.col(block),
                loss=pl.col(metric),
            )
        )
    return pl.concat(frames)


def monthly_differences(*, paired: pl.DataFrame) -> pl.DataFrame:
    """Return each block's mean paired difference (treatment minus reference) and row count.

    Args:
        paired: The output of `pair_frame`.

    Returns:
        Columns `month`, `difference`, and `rows`, sorted by block.
    """
    return (
        paired.filter(pl.col("arm") == "treatment")
        .select("time", "seed", "month", treatment="loss")
        .join(
            paired.filter(pl.col("arm") == "reference").select("time", "seed", reference="loss"),
            on=["time", "seed"],
        )
        .group_by("month")
        .agg(difference=(pl.col("treatment") - pl.col("reference")).mean(), rows=pl.len())
        .sort("month")
    )


def t_interval(*, paired: pl.DataFrame, level: float) -> tuple[float, float]:
    """Return a t interval of the mean of the per-block mean differences, averaged over seeds.

    Args:
        paired: The output of `pair_frame`.
        level: The coverage in percent.

    Returns:
        The lower and upper bounds.
    """
    values = monthly_differences(paired=paired)["difference"].to_numpy()
    if values.size < 2:
        return float("nan"), float("nan")
    half = (
        stats.t.ppf(0.5 + level / 200.0, values.size - 1)
        * values.std(ddof=1)
        / np.sqrt(values.size)
    )
    return float(values.mean() - half), float(values.mean() + half)


def resample_blocks(
    *, months: list[str], kind: Literal["season", "block3"], rng: np.random.Generator
) -> np.ndarray:
    """Return the indices of the months in one resample.

    Args:
        months: The `YYYY-MM` blocks, sorted.
        kind: `season` resamples months within their season, so every resample keeps the window's
            mix of winters and summers; `block3` resamples moving blocks of `BLOCK_MONTHS`
            consecutive months.
        rng: The random generator.

    Returns:
        Indices into `months`, as many as `months`.
    """
    n = len(months)
    if kind == "season":
        season_of = [
            next(name for name, numbers in SEASONS.items() if int(month[5:7]) in numbers)
            for month in months
        ]
        out = np.empty(n, dtype=np.int64)
        for season in set(season_of):
            members = np.array([i for i, name in enumerate(season_of) if name == season])
            out[members] = rng.choice(members, size=len(members), replace=True)
        return out
    width = min(BLOCK_MONTHS, n)
    starts = rng.integers(0, n - width + 1, size=-(-n // width))
    return np.concatenate([np.arange(start, start + width) for start in starts])[:n]


def sensitivity_interval(
    *,
    paired: pl.DataFrame,
    kind: Literal["season", "block3"],
    level: float,
    n_resamples: int = N_RESAMPLES,
) -> tuple[float, float]:
    """Bound the mean paired difference by resampling months within season, or in 3-month blocks.

    Args:
        paired: The output of `pair_frame` with `block="month"`.
        kind: The resampling (see `resample_blocks`).
        level: The coverage in percent.
        n_resamples: The number of resamples.

    Returns:
        The lower and upper bounds of the row-weighted mean difference.
    """
    table = monthly_differences(paired=paired)
    months = table["month"].to_list()
    difference = table["difference"].to_numpy()
    rows = table["rows"].to_numpy().astype(np.float64)
    rng = np.random.default_rng(SENSITIVITY_SEED)
    means = np.empty(n_resamples)
    for i in range(n_resamples):
        pick = resample_blocks(months=months, kind=kind, rng=rng)
        means[i] = (difference[pick] * rows[pick]).sum() / rows[pick].sum()
    tail = (100.0 - level) / 2.0
    lower, upper = np.percentile(means, [tail, 100.0 - tail])
    return float(lower), float(upper)


def contrast(
    *,
    losses: pl.DataFrame,
    origin: str,
    treatment: str,
    reference: str,
    level: float,
    block: str,
    metric: str = "ae",
    reference_factor: float = 1.0,
    sensitivities: bool = False,
) -> dict[str, Any]:
    """Return one paired contrast: the estimate, the bootstrap and t intervals, and the MAEs.

    Args:
        losses: The per-row losses.
        origin: The origin.
        treatment: The treatment system.
        reference: The reference system.
        level: The coverage in percent.
        block: The resampled block column.
        metric: The loss column.
        reference_factor: The reference's loss factor.
        sensitivities: Whether to add the two sensitivity intervals (needs `block="month"`).

    Returns:
        The contrast's numbers.
    """
    paired = pair_frame(
        losses=losses,
        origin=origin,
        treatment=treatment,
        reference=reference,
        metric=metric,
        block=block,
        reference_factor=reference_factor,
    )
    means = dict(paired.group_by("arm").agg(pl.col("loss").mean()).iter_rows())
    lower, upper = bootstrap_difference_at_level(
        losses=paired,
        treatment="treatment",
        reference="reference",
        metric="loss",
        level=level,
        n_resamples=N_RESAMPLES,
    )
    t_lower, t_upper = t_interval(paired=paired, level=level)
    result: dict[str, Any] = {
        "origin": origin,
        "treatment": treatment,
        "reference": reference,
        "reference_factor": reference_factor,
        "metric": metric,
        "level_pct": level,
        "block": block,
        "blocks": int(paired["month"].n_unique()),
        "treatment_mean": float(means["treatment"]),
        "reference_mean": float(means["reference"]),
        "estimate": float(means["treatment"] - means["reference"]),
        "bootstrap_lower": lower,
        "bootstrap_upper": upper,
        "t_lower": t_lower,
        "t_upper": t_upper,
    }
    if sensitivities:
        for kind in ("season", "block3"):
            low, high = sensitivity_interval(paired=paired, kind=kind, level=level)
            result[f"{kind}_lower"] = low
            result[f"{kind}_upper"] = high
    return result


def verdict(*, c1: dict[str, Any], plain: dict[str, Any]) -> str:
    """Map C1 and the plain contrast to the pre-registered verdict.

    Args:
        c1: C1 (K1 against 0.98 times `gk`).
        plain: K1 against `gk`.

    Returns:
        `supported`, `refuted`, `small gain`, or `inconclusive`.
    """
    if c1["bootstrap_upper"] < 0 and c1["t_upper"] < 0:
        return "supported"
    if plain["bootstrap_lower"] > 0 and plain["t_lower"] > 0:
        return "refuted"
    if plain["bootstrap_upper"] < 0 and plain["t_upper"] < 0:
        return "small gain"
    return "inconclusive"


def zero_threshold_verdict(*, result: dict[str, Any]) -> str:
    """Map a contrast with threshold zero to `supported`, `refuted`, or `inconclusive`.

    Args:
        result: The contrast.

    Returns:
        `supported` if both upper bounds are below zero, `refuted` if both lower bounds are above
        zero, else `inconclusive`.
    """
    if result["bootstrap_upper"] < 0 and result["t_upper"] < 0:
        return "supported"
    if result["bootstrap_lower"] > 0 and result["t_lower"] > 0:
        return "refuted"
    return "inconclusive"


def print_contrast(*, name: str, result: dict[str, Any]) -> None:
    """Print one contrast on one line."""
    print(
        f"{name}: {result['treatment']} - {result['reference_factor']:g} x {result['reference']} "
        f"({result['origin']}) = {result['estimate']:.1f}, {result['level_pct']}% bootstrap "
        f"[{result['bootstrap_lower']:.1f}, {result['bootstrap_upper']:.1f}], t "
        f"[{result['t_lower']:.1f}, {result['t_upper']:.1f}], {result['blocks']} blocks",
        flush=True,
    )


def write_json(*, path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON file atomically."""
    write_atomic(path=path, text=json.dumps(payload, indent=1, default=str) + "\n")


# ---------------------------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------------------------


def stage_a_failures(*, settings: RunSettings, root: Path) -> tuple[int, int]:
    """Return how many of stage A's chains failed or are unfinished, and how many there are.

    Args:
        settings: The run settings.
        root: The output folder.

    Returns:
        The failed count and the total.
    """
    jobs = plan_jobs(settings=settings, phase="A")
    failed = sum(
        1
        for job in jobs
        if failure_path(root=root, arm=job.arm, month=job.month, seed=job.seed).exists()
        or not (
            chain_dir(root=root, arm=job.arm, month=job.month, seed=job.seed) / "done.json"
        ).exists()
    )
    return failed, len(jobs)


def score_screen(*, settings: RunSettings, root: Path, source: Path) -> None:
    """Score the screen months (interim) and write the futility gate's decision."""
    months = list(settings.country.screen_months)
    national, _ = gather(
        settings=settings,
        root=root,
        arms_seeds={"k1": settings.seeds, "k1-12": settings.seeds},
        months=months,
        source=source,
        benchmark_systems=["gk", "neso"],
    )
    table = metrics(rows=national)
    mae = {(row["origin"], row["system"]): row["mae_mw"] for row in table.iter_rows(named=True)}
    failed, total = stage_a_failures(settings=settings, root=root)
    result = futility_gate(
        k1_mae_mw=mae[("09utc", "k1")],
        gk_mae_mw=mae[("09utc", "gk")],
        failed_chains=failed,
        total_chains=total,
    )
    payload = {
        "interim": True,
        "months": months,
        "metrics": table.to_dicts(),
        "k1_mae_mw": result.k1_mae_mw,
        "gk_mae_mw": result.gk_mae_mw,
        "gk_mae_mw_in_plan": SCREEN_GK_MAE_MW,
        "failed_chains": failed,
        "total_chains": total,
        "advance": result.advance,
        "reasons": list(result.reasons),
    }
    print(table)
    print(f"Interim screen: advance = {result.advance}; {list(result.reasons)}")
    write_json(path=root / "scores" / "screen.json", payload=payload)


def score_controls(*, settings: RunSettings, root: Path, source: Path) -> None:
    """Score each control against K1 on the screen months (interim), with the audit triggers."""
    seeds = settings.control_seeds
    months = list(settings.country.screen_months)
    national, regional = gather(
        settings=settings,
        root=root,
        arms_seeds={"k1": seeds} | dict.fromkeys(CONTROL_ARMS, seeds),
        months=months,
        source=source,
        benchmark_systems=[],
        regional=True,
    )
    coldest = slice_masks(rows=national)["coldest_tenth_of_days"].fill_null(value=False)
    results: dict[str, dict] = {}
    for control in CONTROL_ARMS:
        if control == NO_HISTORY_ARM:
            cold = contrast(
                losses=national.filter(coldest),
                origin="09utc",
                treatment=control,
                reference="k1",
                level=SECONDARY_LEVEL,
                block="iso_week",
            )
            results[f"{control}_coldest_tenth_of_days"] = cold
            print_contrast(name=f"control {control} coldest tenth of days", result=cold)
        result = contrast(
            losses=national,
            origin="09utc",
            treatment=control,
            reference="k1",
            level=SECONDARY_LEVEL,
            block="iso_week",
        )
        change = float(result["treatment_mean"]) / float(result["reference_mean"]) - 1
        regional_change = regional_mae_change(regional=regional, treatment=control)
        results[control] = result | {
            "mae_change_share": change,
            "regional_mae_change_share": regional_change,
            "audit_trigger": audit_trigger(change=change, regional_change=regional_change),
        }
        print_contrast(name=f"control {control}", result=result)
        print(f"  national MAE change {change:+.2%}, regional {regional_change:+.2%}")
    write_json(
        path=root / "scores" / "controls.json", payload={"interim": True, "controls": results}
    )


def regional_mae_change(*, regional: pl.DataFrame, treatment: str) -> float:
    """Return the treatment's pooled GSP-group MAE over K1's, minus 1.

    Args:
        regional: The output of `regional_chain_losses`, every system.
        treatment: The treatment arm.

    Returns:
        The relative change of the mean absolute error over every group and scored hour.
    """
    means = dict(regional.group_by("system").agg(pl.col("ae").mean()).iter_rows())
    return float(means[treatment] / means["k1"] - 1)


def audit_trigger(*, change: float, regional_change: float) -> bool:
    """Return whether a control moved the national or regional MAE by more than 5% either way."""
    return abs(change) > AUDIT_SHARE or abs(regional_change) > AUDIT_SHARE


def score_final(*, settings: RunSettings, root: Path, source: Path) -> None:
    """Score every development month: C1 to C7, the verdict, the slices, and the tails."""
    months = list(settings.country.dev_months)
    arms_seeds = {"k1": settings.seeds, "k1-12": settings.seeds}
    national, regional = gather(
        settings=settings,
        root=root,
        arms_seeds=arms_seeds,
        months=months,
        source=source,
        benchmark_systems=list(BENCHMARK_COLUMNS),
        level_following_arm=True,
        regional=True,
    )
    results: dict[str, dict] = {}
    for planned in (*CONTRASTS, PLAIN_CONTRAST):
        if planned.needs is not None:
            results[planned.name] = {"pending": planned.needs}
            print(f"{planned.name}: pending, needs {planned.needs}", flush=True)
            continue
        result = contrast(
            losses=national,
            origin=planned.origin,
            treatment=planned.treatment,
            reference=planned.reference,
            level=CONTRAST_LEVEL,
            block="month",
            reference_factor=planned.factor,
            sensitivities=True,
        )
        if planned.sensitivity_reference is not None:
            extra = benchmark_losses_0930(national=national, source=source, months=months)
            result["sensitivity_0930"] = contrast(
                losses=pl.concat([national, extra], how="diagonal_relaxed"),
                origin=planned.origin,
                treatment=planned.treatment,
                reference=planned.sensitivity_reference,
                level=CONTRAST_LEVEL,
                block="month",
            )
        results[planned.name] = result
        print_contrast(name=planned.name, result=result)
    decision = verdict(c1=results["C1"], plain=results[PLAIN_CONTRAST.name])
    for name, result in results.items():
        if name not in {"C1", PLAIN_CONTRAST.name} and "pending" not in result:
            result["verdict"] = zero_threshold_verdict(result=result)
    print(f"Verdict (C1): {decision}", flush=True)
    out = root / "scores"
    write_json(path=out / "final.json", payload={"months": months, "contrasts": results})
    write_json(path=out / "verdict.json", payload={"verdict": decision, "C1": results["C1"]})
    slices = slice_table(losses=national)
    slices.write_parquet(out / "slices.parquet")
    temperature_deciles(losses=national).write_parquet(out / "temperature_deciles.parquet")
    regional_table(losses=regional).write_parquet(out / "regional.parquet")
    national.write_parquet(out / "rows.parquet")
    print(slices.filter(pl.col("slice") == "all"))


def benchmark_losses_0930(
    *, national: pl.DataFrame, source: Path, months: list[str]
) -> pl.DataFrame:
    """Return NESO's forecast of the 09:30 UTC sensitivity row as a benchmark system `neso_0930`.

    Args:
        national: The national losses, whose `time` and slice columns the rows share.
        source: Experiment 793's data folder.
        months: The scored months.

    Returns:
        Per-row median losses of `neso_0930` at the headline origin, with `seed` set to
        `BENCHMARK_SEED`, on the rows where NESO's 09:30 forecast exists.
    """
    rows = scored_national_rows(source=source, origin="09utc", months=months)
    del national
    return rows.filter(pl.col("neso_0930").is_not_null()).with_columns(
        **median_losses(median=pl.col("neso_0930")),
        origin=pl.lit("09utc"),
        system=pl.lit("neso_0930"),
        seed=pl.lit(BENCHMARK_SEED),
        iso_week=pl.col("local_date").dt.strftime("%G-W%V"),
    )


def require_joined_rows(*, joined: int, expected: int, label: str) -> None:
    """Raise unless a join of forecasts and scored rows kept every expected row, and some rows.

    Args:
        joined: The rows after the join.
        expected: The forecast rows whose hour is a scored hour.
        label: What was joined, for the message.

    Raises:
        RuntimeError: If the join is empty or its row count differs from the expected count.
    """
    if joined == 0 or joined != expected:
        msg = f"{label}: the join kept {joined} rows, expected {expected} (and at least 1)"
        raise RuntimeError(msg)


def score_validation(*, settings: RunSettings, root: Path, source: Path) -> None:
    """Score the smoke chains' held-out rows: every arm against K1, and count the benchmark rows.

    The held-out weeks lie inside the training window, so the scored rows cover every development
    month. An empty or short join raises, so a smoke can never pass with an empty metrics table.
    """
    month = settings.country.screen_months[0]
    arms = [
        arm.name
        for arm in settings.arms
        if (chain_dir(root=root, arm=arm.name, month=month, seed=0) / "done.json").exists()
    ]
    if "k1" not in arms:
        msg = f"no finished smoke chain of k1 for {month} under {root}"
        raise FileNotFoundError(msg)
    rows = scored_national_rows(
        source=source, origin="09utc", months=list(settings.country.dev_months)
    )
    scored_times = rows["time"]
    frames = []
    for arm in arms:
        if settings.arm(name=arm).origin != "09utc":
            continue
        forecasts = read_chain(
            settings=settings, root=root, arm=arm, month=month, seed=0, kind="val"
        )
        expected = forecasts.filter(
            (pl.col("series_id") == NATIONAL_SERIES_ID) & pl.col("time").is_in(scored_times)
        ).height
        frame = national_chain_losses(
            settings=settings, root=root, arm=arm, month=month, seed=0, kind="val", rows=rows
        )
        require_joined_rows(joined=frame.height, expected=expected, label=f"validation {arm}")
        frames.append(frame)
    losses = pl.concat(frames, how="diagonal_relaxed").with_columns(
        iso_week=pl.col("local_date").dt.strftime("%G-W%V")
    )
    print(metrics(rows=losses))
    write_json(
        path=root / "scores" / "validation.json",
        payload={
            "month": month,
            "arms": arms,
            "benchmark_rows": rows.height,
            "validation_rows_per_arm": {str(frame["system"][0]): frame.height for frame in frames},
        },
    )


SCORERS: Final[dict[str, Callable[..., None]]] = {
    "screen": score_screen,
    "controls": score_controls,
    "final": score_final,
}


def main() -> None:
    """Run one scoring mode, or the validation scoring of a smoke run."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("--mode", choices=MODES, default="final")
    parser.add_argument(
        "--accept-fingerprint",
        action="append",
        default=[],
        help="a code fingerprint of finished chains the scorer may read besides the current one",
    )
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    foreign = foreign_chains(root=root, accepted=frozenset(args.accept_fingerprint))
    if foreign:
        print(
            f"Refused: {len(foreign)} chains finished under other code, e.g. "
            f"{dict(list(foreign.items())[:3])}; rerun them or pass --accept-fingerprint <sha>.",
            file=sys.stderr,
        )
        sys.exit(EXIT_GATE)
    (root / "scores").mkdir(parents=True, exist_ok=True)
    source = source_dir(settings=settings)
    if args.smoke:
        score_validation(settings=settings, root=root, source=source)
        return
    months = {
        "screen": settings.country.screen_months,
        "controls": settings.country.screen_months,
        "final": settings.country.dev_months,
    }[args.mode]
    check_months(settings=settings, months=list(months), sealed=args.sealed)
    SCORERS[args.mode](settings=settings, root=root, source=source)


if __name__ == "__main__":
    main()
