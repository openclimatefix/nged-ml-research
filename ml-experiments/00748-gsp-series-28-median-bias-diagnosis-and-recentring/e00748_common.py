"""Shared paths, constants, loaders, and scoring for experiment 748.

Experiment 748 diagnoses the high median forecast of experiment 740's arm R at series 28 (Bicker Fen
132kV, D1) and tests a post-hoc shift of every quantile by the median of recent errors. Everything
here reads experiment 740's stored files and writes only under experiment 748's data folder.
"""

from datetime import timedelta
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

E740: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00740-gsp-retrain-after-series-28-sign-repair"
"""Experiment 740's data folder, read only."""

OUT: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00748-gsp-series-28-median-bias-diagnosis-and-recentring"
)
"""Experiment 748's data folder."""

PREDS: Final[Path] = E740 / "arm_R" / "work" / "gsp" / "seed_preds13" / "K_LG35_B1"
"""Arm R's stored 13-level forecasts, one file per fold and seed, share of capacity."""

LOSSES: Final[Path] = E740 / "arm_R" / "scores" / "test" / "losses"
"""Arm R's stored per-row losses (with the cleaned `observed` truth), one file per fold."""

MONTHS: Final[tuple[str, ...]] = tuple(
    f"{y}-{m:02d}" for y, m in [(2025, 11), (2025, 12)] + [(2026, k) for k in range(1, 11)]
)
"""The 12 monthly folds."""

SEEDS: Final[tuple[int, ...]] = (0, 1)
"""Arm R's two seeds."""

SERIES_28: Final[int] = 28
SERIES_27: Final[int] = 27
CAPACITY_MW: Final[dict[int, float]] = {28: 170.9, 27: 384.3}
"""Effective capacity per grid supply point series, MW (experiment 740)."""

LEVELS: Final[tuple[float, ...]] = (
    0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, 0.99,
)  # fmt: skip
"""NGED's 13 delivery quantile levels."""

COLUMNS: Final[tuple[str, ...]] = tuple(f"q{round(q * 100):02d}" for q in LEVELS)
"""The 13 quantile columns, in level order."""

WINDOW_START: Final[timedelta] = timedelta(hours=3)
"""The scored window starts 3 hours after the native 09:00 UTC origin, at 12:00 UTC."""

WINDOW_LENGTH: Final[timedelta] = timedelta(days=14)
"""The scored window is 14 days long."""

LAG_CAP: Final[timedelta] = timedelta(hours=3, minutes=30)
"""The newest reading known at a native origin is this much older than the origin."""

MIN_ERRORS: Final[int] = 3 * 48
"""Fewer errors than 3 days of half-hours in the trailing window give a zero shift."""

ARMS: Final[dict[str, tuple[int, float]]] = {
    "S14": (14, 1.0),
    "S28": (28, 1.0),
    "S56": (56, 1.0),
    "S28h": (28, 0.5),
}
"""Each recentring arm's trailing window in days and the fraction of the median error applied."""

EXPLORATORY: Final[tuple[str, ...]] = ("oracle", "S28dn")
"""Arms outside the verdict: the monthly hindsight oracle, and the day-and-night shift."""

DAY_HOURS: Final[tuple[int, int]] = (9, 15)
"""S28dn's midday block: valid hours 09 to 15 UTC inclusive (09:00 to 15:30)."""

SELECTION_END: Final[str] = "2026-07-01"
"""Selection uses origins before 2026-07 and valid times before this date only."""

FAMILY_LEVEL: Final[float] = 100 * (1 - 0.05 / 2)
"""Bonferroni over the 2 verdict contrasts."""

N_RESAMPLES: Final[int] = 10_000
"""Bootstrap resamples per interval."""


def load_forecasts(*, month: str, seed: int) -> pl.DataFrame:
    """Return one fold's stored forecasts for one seed, windowed and relabelled to 12:00 UTC.

    Args:
        month: The fold, such as "2025-11".
        seed: The seed, 0 or 1.

    Returns:
        One row per series, 12:00 UTC origin, and valid time inside the 14-day window, with the
        native origin in `native_init`, the 13 quantile columns sorted per row, and `seed`.
    """
    frame = pl.read_parquet(PREDS / f"{month}_s{seed}.parquet")
    start = pl.col("power_fcst_init_time") + WINDOW_START
    frame = frame.filter(
        pl.col("valid_time") >= start, pl.col("valid_time") < start + WINDOW_LENGTH
    ).with_columns(native_init=pl.col("power_fcst_init_time"), power_fcst_init_time=start)
    values = np.sort(frame.select(COLUMNS).to_numpy().astype(np.float64), axis=1)
    return frame.select(
        pl.col("time_series_id").cast(pl.Int32),
        "power_fcst_init_time",
        "native_init",
        "valid_time",
        *[pl.Series(c, values[:, i]) for i, c in enumerate(COLUMNS)],
        pl.col("mean").cast(pl.Float64),
        seed=pl.lit(seed, dtype=pl.Int64),
    )


def load_truth() -> pl.DataFrame:
    """Return the cleaned readings experiment 740 scored, one per series and valid time.

    Returns:
        `time_series_id`, `valid_time`, and `observed` (share of capacity, right sign).
    """
    parts = [
        pl.read_parquet(
            LOSSES / f"{m}.parquet", columns=["time_series_id", "valid_time", "observed"]
        )
        for m in MONTHS
    ]
    truth = (
        pl.concat(parts)
        .unique(subset=["time_series_id", "valid_time"])
        .sort("time_series_id", "valid_time")
    )
    if truth.select("time_series_id", "valid_time").is_duplicated().any():
        msg = "two different readings at one series and valid time"
        raise ValueError(msg)
    return truth


def pinball(*, q: np.ndarray, y: np.ndarray, level: float) -> np.ndarray:
    """Return the pinball loss of quantile forecast `q` at `level` for readings `y`.

    Args:
        q: The quantile forecast.
        y: The readings.
        level: The quantile level.

    Returns:
        The pinball loss per row.
    """
    d = y - q
    return np.maximum(level * d, (level - 1.0) * d)


def score(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Return the per-row losses of a forecast frame joined to its readings.

    Args:
        frame: Forecast rows with the 13 quantile columns and `observed`.

    Returns:
        The keys plus `crps13` (twice the mean pinball over 13 levels, share of capacity),
        `err` (median minus reading), `below50`, `abs_err`, `in90`, the one-sided tail misses and
        pinball losses at q01, q05, q95, and q99, and `lead_days`.
    """
    y = frame["observed"].to_numpy()
    qs = {c: frame[c].to_numpy() for c in COLUMNS}
    crps = 2.0 * np.mean(
        [pinball(q=qs[c], y=y, level=lv) for c, lv in zip(COLUMNS, LEVELS, strict=True)], axis=0
    )
    lead = (frame["valid_time"] - frame["power_fcst_init_time"]).dt.total_minutes().to_numpy() / (
        60 * 24
    )
    return frame.select(
        "time_series_id", "power_fcst_init_time", "valid_time", "seed"
    ).with_columns(
        observed=pl.Series(y),
        crps13=pl.Series(crps),
        err=pl.Series(qs["q50"] - y),
        below50=pl.Series((y < qs["q50"]).astype(np.float64)),
        abs_err=pl.Series(np.abs(qs["q50"] - y)),
        in90=pl.Series(((y >= qs["q05"]) & (y <= qs["q95"])).astype(np.float64)),
        below_q01=pl.Series((y < qs["q01"]).astype(np.float64)),
        below_q05=pl.Series((y < qs["q05"]).astype(np.float64)),
        above_q95=pl.Series((y > qs["q95"]).astype(np.float64)),
        above_q99=pl.Series((y > qs["q99"]).astype(np.float64)),
        pinball_q01=pl.Series(pinball(q=qs["q01"], y=y, level=0.01)),
        pinball_q05=pl.Series(pinball(q=qs["q05"], y=y, level=0.05)),
        pinball_q95=pl.Series(pinball(q=qs["q95"], y=y, level=0.95)),
        pinball_q99=pl.Series(pinball(q=qs["q99"], y=y, level=0.99)),
        lead_days=pl.Series(lead),
    )
