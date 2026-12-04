"""Tests that the recentring shift reads only readings known at the origin and matches an oracle."""

from datetime import UTC, datetime, timedelta

import e00748_common as c
import e00748_shift as s
import numpy as np
import polars as pl


def _synthetic(*, n_days: int, rng: np.random.Generator) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return daily-origin forecasts with a zero median and random readings for one series."""
    first = datetime(2026, 1, 1, 9, tzinfo=UTC)
    rows = [
        (
            first + timedelta(days=d),
            first + timedelta(days=d) + c.WINDOW_START + timedelta(minutes=30 * h),
        )
        for d in range(n_days)
        for h in range(14 * 48)
    ]
    rows = [(native, native + c.WINDOW_START, valid) for native, valid in rows]
    frame = pl.DataFrame(
        rows, schema=["native_init", "power_fcst_init_time", "valid_time"], orient="row"
    ).with_columns(
        time_series_id=pl.lit(28, dtype=pl.Int32),
        seed=pl.lit(0, dtype=pl.Int64),
        **{q: pl.lit(lv - 0.5) for q, lv in zip(c.COLUMNS, c.LEVELS, strict=True)},
    )
    times = frame["valid_time"].unique().sort()
    truth = pl.DataFrame(
        {
            "time_series_id": pl.Series([28] * len(times), dtype=pl.Int32),
            "valid_time": times,
            "observed": rng.normal(size=len(times)),
        }
    )
    return frame, truth


def test_shift_matches_oracle_and_ignores_later_readings() -> None:
    """The shift is the median of readings in (cutoff - K days, cutoff], and nothing later."""
    rng = np.random.default_rng(seed=1)
    forecasts, truth = _synthetic(n_days=20, rng=rng)
    _, table = s.recentre(forecasts=forecasts, truth=truth, days=7, fraction=1.0)
    native = datetime(2026, 1, 15, 9, tzinfo=UTC)
    cutoff = native - c.LAG_CAP
    oracle = truth.filter(
        pl.col("valid_time") > cutoff - timedelta(days=7), pl.col("valid_time") <= cutoff
    )
    # The median forecast is 0, so each error is the reading itself; readings before the first
    # origin's window carry no error.
    got = table.filter(pl.col("native_init") == native).row(0, named=True)
    assert got["n_errors"] == oracle.height
    assert np.isclose(got["shift"], float(np.median(oracle["observed"].to_numpy())))
    later = truth.with_columns(
        observed=pl.when(pl.col("valid_time") > cutoff)
        .then(pl.col("observed") + 100.0)
        .otherwise(pl.col("observed"))
    )
    _, table_later = s.recentre(forecasts=forecasts, truth=later, days=7, fraction=1.0)
    again = table_later.filter(pl.col("native_init") == native).row(0, named=True)
    assert again["shift"] == got["shift"]


def test_warm_up_gives_zero_shift_and_fraction_scales() -> None:
    """Origins with under 3 days of errors are not shifted; the fraction halves the shift."""
    rng = np.random.default_rng(seed=2)
    forecasts, truth = _synthetic(n_days=10, rng=rng)
    _, full = s.recentre(forecasts=forecasts, truth=truth, days=7, fraction=1.0)
    _, half = s.recentre(forecasts=forecasts, truth=truth, days=7, fraction=0.5)
    first = full.sort("native_init").row(0, named=True)
    assert first["shift"] == 0.0
    assert first["n_errors"] < c.MIN_ERRORS
    assert np.allclose(half["shift"].to_numpy(), 0.5 * full["shift"].to_numpy())


def test_shifted_quantiles_move_by_the_shift() -> None:
    """Every quantile of a shifted origin moves by exactly that origin's shift."""
    rng = np.random.default_rng(seed=3)
    forecasts, truth = _synthetic(n_days=12, rng=rng)
    shifted, table = s.recentre(forecasts=forecasts, truth=truth, days=7, fraction=1.0)
    last = table.sort("native_init").row(-1, named=True)
    rows = shifted.filter(pl.col("native_init") == last["native_init"])
    assert np.allclose(rows["q50"].to_numpy(), last["shift"])
    assert np.allclose(rows["q99"].to_numpy(), 0.49 + last["shift"])
