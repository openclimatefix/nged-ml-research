# ruff: noqa: ANN201, D103
"""Experiment 762, test 3: synthetic-array tests of the calibration arithmetic and its guards.

The tests need numpy only. The perturbation check (b) of the plan is `test_fit_ignores_future`.
"""

import e00762_primary_calib as calib  # ty: ignore[unresolved-import]
import numpy as np
import pytest

DAY = calib.SECONDS_PER_DAY
HOUR = calib.SECONDS_PER_HOUR
LEVEL_Z = np.array([-2.33, -1.64, -1.28, -0.67, -0.25, 0.0, 0.25, 0.67, 1.28, 1.64, 2.33])


def _quantiles(*, centre: np.ndarray, spread: float = 1.0) -> np.ndarray:
    return (centre[:, None] + spread * LEVEL_Z[None, :]).astype(np.float32)


def _cold_rows(
    *,
    refit_index: int,
    start_s: int,
    n: int,
    seed: int,
    bias: float = 1.0,
    lower_tail: float = 0.0,
) -> calib.ColdRows:
    """Rows whose truth sits `bias` above the forecast median, with a lower tail that is too thin.

    The truth has the forecast's own spread (1 point) and, in one row in ten, drops by `lower_tail`.
    """
    generator = np.random.default_rng(seed)
    centre = generator.normal(10.0, 1.0, size=n)
    drop = lower_tail * (generator.uniform(size=n) < 0.1)
    y = centre + bias + generator.normal(0.0, 1.0, size=n) - drop
    return calib.ColdRows(
        refit_index=refit_index,
        y=y.astype(np.float32),
        served=_quantiles(centre=centre),
        weight=np.ones(n, dtype=np.float32),
        group=np.zeros(n, dtype=np.int64),
        valid_s=start_s + np.arange(n, dtype=np.int64) * 1800,
    )


def test_cold_weight_ramps_and_needs_night():
    temperature = np.array([6.0, 5.0, 4.0, 3.0, 0.0, 0.0, np.nan])
    elevation = np.array([-20.0, -20.0, -20.0, -20.0, -20.0, 10.0, -20.0])
    weight = calib.cold_weight(temperature_c=temperature, elevation_deg=elevation)
    assert weight.tolist() == [0.0, 0.0, 0.5, 1.0, 1.0, 0.0, 0.0]


def test_t1_identity_at_zero_weight_and_at_unit_parameters():
    q = _quantiles(centre=np.arange(5, dtype=np.float64))
    zero = calib.apply_t1(q=q, weight=np.zeros(5, np.float32), shift=3.0, factor=2.0)
    assert np.allclose(zero, q)
    unit = calib.apply_t1(q=q, weight=np.ones(5, np.float32), shift=0.0, factor=1.0)
    assert np.allclose(unit, q)


def test_t1_shifts_all_and_widens_only_the_lower_bands():
    q = _quantiles(centre=np.zeros(1))
    out = calib.apply_t1(q=q, weight=np.ones(1, np.float32), shift=1.0, factor=2.0)
    assert np.isclose(out[0, 5], 1.0)
    assert np.allclose(out[0, 6:], q[0, 6:] + 1.0)
    assert np.allclose(out[0, :5], 1.0 + 2.0 * q[0, :5])
    assert (np.diff(out, axis=1) >= 0).all()


def test_t1_weight_scales_the_adjustment_linearly():
    q = _quantiles(centre=np.zeros(1))
    half = calib.apply_t1(q=q, weight=np.full(1, 0.5, np.float32), shift=2.0, factor=2.0)
    assert np.isclose(half[0, 5], 1.0)
    assert np.isclose(half[0, 0], 1.0 + 1.5 * q[0, 0])


def test_fit_recovers_a_known_shift_and_widening():
    pack = _cold_rows(refit_index=0, start_s=0, n=6000, seed=1, bias=1.0)
    params = calib.fit_t1(y=pack.y, q=pack.served, weight=pack.weight)
    assert params.fitted
    assert 0.7 < params.shift < 1.3
    assert params.factor < 1.3
    thin = _cold_rows(refit_index=0, start_s=0, n=6000, seed=1, bias=0.0, lower_tail=4.0)
    widened = calib.fit_t1(y=thin.y, q=thin.served, weight=thin.weight)
    assert widened.factor > 1.5


def test_fit_with_too_few_rows_is_the_identity():
    pack = _cold_rows(refit_index=0, start_s=0, n=calib.MIN_FIT_ROWS - 1, seed=2)
    params = calib.fit_t1(y=pack.y, q=pack.served, weight=pack.weight)
    assert (params.factor, params.shift, params.fitted) == (1.0, 0.0, False)


def test_fit_lowers_crps_on_its_own_rows():
    pack = _cold_rows(refit_index=0, start_s=0, n=4000, seed=3)
    params = calib.fit_t1(y=pack.y, q=pack.served, weight=pack.weight)
    adjusted = calib.apply_t1(
        q=pack.served, weight=pack.weight, shift=params.shift, factor=params.factor
    )
    assert (
        calib.crps_rows(y=pack.y, q=adjusted).mean()
        < calib.crps_rows(y=pack.y, q=pack.served).mean()
    )


def test_fit_ignores_future():
    """Perturbation check (b): scrambling all rows from refit k's first origin on changes no fit."""
    first_origin_s = 400 * DAY
    packs = [
        _cold_rows(refit_index=0, start_s=first_origin_s - 100 * DAY, n=2000, seed=4),
        _cold_rows(refit_index=1, start_s=first_origin_s, n=2000, seed=5),
        _cold_rows(refit_index=2, start_s=first_origin_s + 60 * DAY, n=2000, seed=6),
    ]
    calib.assert_fit_ignores_future(
        packs=packs, refit_index=1, first_origin_s=first_origin_s, group=0
    )


def test_fit_check_detects_a_leaky_fit():
    """The check must fail on a fit that reads the refit's own rows."""
    first_origin_s = 400 * DAY
    packs = [
        _cold_rows(refit_index=0, start_s=first_origin_s - 100 * DAY, n=2000, seed=4, bias=0.2),
        _cold_rows(refit_index=1, start_s=first_origin_s, n=2000, seed=5, bias=2.5),
    ]
    honest = calib.fit_t1_for_refit(
        packs=packs, refit_index=1, first_origin_s=first_origin_s, group=0
    )
    leaky = calib.fit_t1_cross(packs=packs, held_in=0, group=0)
    assert honest != leaky
    scrambled = calib.corrupt_from(packs=packs, first_origin_s=first_origin_s, seed=0)
    assert calib.fit_t1_cross(packs=scrambled, held_in=0, group=0) != leaky


def test_walk_forward_drops_earlier_rows_that_run_into_the_new_month():
    first_origin_s = 400 * DAY
    early = _cold_rows(refit_index=0, start_s=first_origin_s - 1000 * 1800, n=2000, seed=7)
    kept = (early.valid_s < first_origin_s).sum()
    y, q, w = calib.stack_cold_rows(packs=[early], group=0, cutoff_s=first_origin_s, allowed=[0])
    assert len(y) == kept == len(q) == len(w)
    assert 0 < kept < len(early.y)


def _t2_inputs(*, days: int = 12) -> dict[str, np.ndarray]:
    """One series, a 12:00 UTC origin every day, each forecast valid for 14 days (half-hourly)."""
    first = 100 * DAY + 12 * HOUR
    series, origin, valid = [], [], []
    for d in range(days):
        o = first + d * DAY
        v = o + np.arange(0, 14 * 48) * 1800
        series.append(np.zeros(len(v), np.int64))
        origin.append(np.full(len(v), o, np.int64))
        valid.append(v.astype(np.int64))
    generator = np.random.default_rng(8)
    s, o, v = np.concatenate(series), np.concatenate(origin), np.concatenate(valid)
    return {
        "series": s,
        "origin_s": o,
        "valid_s": v,
        "y": (2.0 + generator.normal(0.0, 0.1, len(v))).astype(np.float32),
        "median": np.zeros(len(v), np.float32),
        "first": np.array([first]),
    }


def test_t2_shift_is_zero_before_day_four_and_the_median_residual_after():
    data = _t2_inputs()
    shifts = calib.t2_shifts(
        series=data["series"],
        origin_s=data["origin_s"],
        valid_s=data["valid_s"],
        y=data["y"],
        median=data["median"],
        first_origin_s=int(data["first"][0]),
    )
    first = int(data["first"][0])
    early = data["origin_s"] < first + 3 * DAY
    late = data["origin_s"] >= first + 6 * DAY
    assert (shifts[early] == 0.0).all()
    assert np.allclose(shifts[late], 2.0, atol=0.05)


def test_t2_shift_ignores_readings_less_than_24_hours_old():
    """Perturbation check (a) for T2."""
    data = _t2_inputs()
    first = int(data["first"][0])
    for day in (4, 7, 11):
        calib.assert_shift_ignores_recent_readings(
            series=data["series"],
            origin_s=data["origin_s"],
            valid_s=data["valid_s"],
            y=data["y"],
            median=data["median"],
            first_origin_s=first,
            target_origin_s=first + day * DAY,
        )


def test_t2_check_detects_a_shift_that_reads_recent_readings(monkeypatch: pytest.MonkeyPatch):
    data = _t2_inputs()
    first = int(data["first"][0])

    def leaky(
        *,
        series: np.ndarray,
        origin_s: np.ndarray,
        valid_s: np.ndarray,
        y: np.ndarray,
        median: np.ndarray,
        first_origin_s: int,
    ) -> np.ndarray:
        return np.full(len(y), float(y.mean()), dtype=np.float32)

    monkeypatch.setattr(calib, "t2_shifts", leaky)
    with pytest.raises(AssertionError):
        calib.assert_shift_ignores_recent_readings(
            series=data["series"],
            origin_s=data["origin_s"],
            valid_s=data["valid_s"],
            y=data["y"],
            median=data["median"],
            first_origin_s=first,
            target_origin_s=first + 7 * DAY,
        )


def test_residual_table_keeps_the_forecast_with_the_latest_origin():
    series = np.zeros(4, np.int64)
    origin = np.array([0, 10, 10, 20], np.int64)
    valid = np.array([30, 30, 40, 40], np.int64)
    residual = np.array([1.0, 2.0, 3.0, np.nan], np.float32)
    s, v, r = calib.residual_table(series=series, origin_s=origin, valid_s=valid, residual=residual)
    assert v.tolist() == [30, 40]
    assert r.tolist() == [2.0, 3.0]
    assert s.tolist() == [0, 0]


def test_block_interval_covers_the_pooled_mean_and_is_wider_with_fewer_blocks():
    generator = np.random.default_rng(9)
    sums = [generator.normal(1.0, 0.5, 8)]
    counts = [np.ones(8)]
    point, low, high = calib.block_interval(
        sums=sums, counts=counts, level=95.0, resamples=2000, seed=0
    )
    assert low < point < high
    assert np.isclose(point, sums[0].mean())


def test_block_interval_is_nan_without_rows():
    point, low, high = calib.block_interval(
        sums=[np.zeros(3)], counts=[np.zeros(3)], level=95.0, resamples=100, seed=0
    )
    assert np.isnan(point)
    assert np.isnan(low)
    assert np.isnan(high)
