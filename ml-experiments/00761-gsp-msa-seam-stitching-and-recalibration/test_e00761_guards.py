# ruff: noqa: D103
"""Experiment 761: tests of the stitching, the calibrator, and the calibrator's leakage guard."""

from datetime import UTC, datetime

import e00761_core as core
import e00761_run as run
import numpy as np
import polars as pl


def _smooth_windows(*, n: int = 3) -> np.ndarray:
    """Return sorted quantiles of a smooth sine with a rising spread, shape (n, 672, 13)."""
    t = np.arange(core.WINDOW)
    centre = 0.3 + 0.1 * np.sin(2 * np.pi * t / 96)
    spread = np.linspace(-1, 1, 13)[None, :] * (0.02 + 0.00005 * t[:, None])
    one = centre[:, None] + spread
    return np.repeat(one[None], n, axis=0)


def test_stitch_leaves_a_continuous_forecast_nearly_unchanged() -> None:
    q = _smooth_windows()
    out = core.stitch(q=q)
    assert np.abs(out - q).max() < 0.01


def test_stitch_removes_a_known_jump_and_changes_nothing_before_it() -> None:
    q = _smooth_windows(n=1)
    jumped = q.copy()
    jumped[:, 2 * core.DAY :, :] += 0.2
    out = core.stitch(q=jumped)
    assert np.abs(out[:, : 2 * core.DAY, :] - core.stitch(q=q)[:, : 2 * core.DAY, :]).max() < 0.01
    first = 2 * core.DAY
    step = np.abs(out[:, first, :] - out[:, first - 1, :])
    assert step.max() < 0.02
    minute = (np.arange(core.WINDOW) * 30 + 720) % 1440
    before = core.seam_excess(median=jumped[:, :, 6] * 100, valid_minute=minute)
    after = core.seam_excess(median=out[:, :, 6] * 100, valid_minute=minute)
    assert before > 1
    assert after < 0.2


def test_stitch_output_is_sorted() -> None:
    out = core.stitch(q=_smooth_windows())
    assert (np.diff(out, axis=2) >= 0).all()


def test_stitch_weights_run_from_one_towards_zero() -> None:
    weights = core.stitch_weights()
    assert weights[0] == 1.0
    assert (np.diff(weights) < 0).all()


def test_calibrator_recovers_a_shift_and_a_spread() -> None:
    generator = np.random.default_rng(0)
    n = 20_000
    truth = generator.normal(0.0, 1.0, n)
    levels = np.array(core.LEVELS)
    from scipy.stats import norm

    narrow = 0.5 * norm.ppf(levels)[None, :] + 0.3
    q = np.repeat(narrow, n, axis=0)
    cal = core.fit_calibrator(q=q, y=truth)
    out = cal.apply(q=q)
    coverage = float(np.mean((truth >= out[:, core.Q05]) & (truth <= out[:, core.Q95])))
    assert abs(coverage - 0.9) < 0.01
    assert abs(float(np.median(truth - out[:, core.Q50]))) < 0.01
    assert abs(cal.spread - 2.0) < 0.1


def test_empty_calibrator_is_the_identity() -> None:
    q = _smooth_windows(n=1)[0]
    cal = core.fit_calibrator(q=np.zeros((0, 13)), y=np.zeros(0))
    assert np.array_equal(cal.apply(q=q), q)


def test_calibration_rows_exclude_valid_times_at_or_after_the_cutoff() -> None:
    n = 10
    ctx = {
        "scored": np.ones(n, dtype=bool),
        "y": np.arange(n, dtype=float),
        "series": np.full(n, 28),
        "valid_us": np.arange(n) * 1_000,
    }
    history = [{"q": np.zeros((n, 13)), "ctx": ctx}]
    q, y = run.calibration_rows(history=history, series=28, cutoff_us=5_000)
    assert len(y) == 5
    assert y.max() == 4
    assert q.shape == (5, 13)


def test_the_calibrator_of_a_fold_ignores_readings_at_or_after_the_cutoff() -> None:
    n = 6
    base = {"scored": np.ones(n, dtype=bool), "series": np.full(n, 28), "valid_us": np.arange(n)}
    quiet = [{"q": np.zeros((n, 13)), "ctx": {**base, "y": np.ones(n)}}]
    noisy_y = np.ones(n)
    noisy_y[3:] = 1e6
    noisy = [{"q": np.zeros((n, 13)), "ctx": {**base, "y": noisy_y}}]
    a = run.calibration_rows(history=quiet, series=28, cutoff_us=3)
    b = run.calibration_rows(history=noisy, series=28, cutoff_us=3)
    assert np.array_equal(a[1], b[1])
    cal_a = core.fit_calibrator(q=a[0], y=a[1])
    cal_b = core.fit_calibrator(q=b[0], y=b[1])
    assert (cal_a.shift, cal_a.spread) == (cal_b.shift, cal_b.spread)


def test_valid_minutes_do_not_overflow_and_start_at_noon() -> None:
    times = pl.datetime_range(
        datetime(2026, 3, 1, 12, tzinfo=UTC),
        datetime(2026, 3, 15, 11, 30, tzinfo=UTC),
        "30m",
        eager=True,
    )
    minutes = run.valid_minutes(keys=pl.DataFrame({"valid_time": times}))
    assert len(minutes) == core.WINDOW
    assert minutes[0] == 720
    assert minutes[47] == 690
    assert minutes[48] == 720
    assert minutes.min() == 0
