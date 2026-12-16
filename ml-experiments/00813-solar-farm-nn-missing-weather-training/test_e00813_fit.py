"""Tests of the fit module's row-level logic: scoring masks, leakage, and the previous-run join."""

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

torch = pytest.importorskip("torch")

import e00813_common as paths  # noqa: E402
import e00813_fit as fit  # noqa: E402


def target_frame() -> pl.DataFrame:
    """Return a small target frame with the columns that `target_configs` reads."""
    rng = np.random.default_rng(0)
    n = 40
    base = datetime(2026, 10, 5, tzinfo=UTC)
    data: dict[str, object] = {
        "series": ["A"] * 20 + ["B"] * 20,
        "init_time": [base] * n,
        "time": [base + timedelta(hours=12 + k) for k in range(n)],
        "lead_hours": [12.0 + k for k in range(n)],
    }
    for name in fit.ENS_COLUMNS:
        data[name] = rng.uniform(1.0, 10.0, size=n)
    for name in paths.SD_EXTRA:
        data[name] = rng.uniform(0.1, 1.0, size=n)
    return pl.DataFrame(data)


def test_scoring_inputs_do_not_depend_on_the_arm_or_repeat_calls() -> None:
    """Member noise and masks are the same for arms A and B and for a repeated call (check ii)."""
    frame = target_frame()
    fill = np.zeros(8)
    clim = (np.ones((frame.height, 8)), np.ones((frame.height, 8)))
    a1 = fit.target_configs(target=frame, names=["A", "B"], arm="A", fill_mean=fill, clim=None)
    a2 = fit.target_configs(target=frame, names=["A", "B"], arm="A", fill_mean=fill, clim=None)
    b = fit.target_configs(target=frame, names=["A", "B"], arm="B", fill_mean=fill, clim=clim)
    for config in ("members25", "members10", "members2"):
        assert np.array_equal(a1[config][0], a2[config][0])
        assert np.array_equal(a1[config][0][:, :8], b[config][0][:, :8])
    assert np.array_equal(a1["full"][0][:, :8], b["full"][0][:, :8])


def test_full_configuration_uses_the_rows_own_weather() -> None:
    """Row i's weather in the full configuration is row i's own ensemble weather (check iii)."""
    frame = target_frame()
    out = fit.target_configs(
        target=frame, names=["A", "B"], arm="A", fill_mean=np.zeros(8), clim=None
    )
    expected = frame.select(list(fit.ENS_COLUMNS)).to_numpy()
    assert np.allclose(out["full"][0][:, :8], expected[:, :8])
    assert (out["whole"][0][:, 11] == 1.0).all()
    assert (out["full"][0][:, 11] == 0.0).all()


def test_stale_inputs_come_from_the_run_one_day_earlier() -> None:
    """The previous-run weather at a valid time is the weather that the run 24 h earlier had."""
    frame = target_frame()
    earlier = frame.with_columns(
        init_time=pl.col("init_time") - timedelta(days=1),
        **{c: pl.col(c) + 100.0 for c in fit.ENS_COLUMNS},
    )
    both = pl.concat([earlier, frame])
    values, valid = fit.stale_inputs(frame=both, target=frame)
    assert valid.all()
    assert np.allclose(values, frame.select(list(fit.ENS_COLUMNS)).to_numpy() + 100.0)
