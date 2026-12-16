"""Tests of stage 2 of experiment 813: calibrator rows, the fold rule, scoring lines, the floor."""

from datetime import UTC, datetime, timedelta

import e00813_common as paths
import e00813_s2_cal as cal
import e00813_s2_score as score
import e00813_score as s1
import numpy as np
import pytest

N_Q = cal.N_QUANTILES


def make_rows(
    *, refit: datetime, n: int = 400, seed: int = 0, y_zero_share: float = 0.0
) -> cal.Rows:
    """Return synthetic rows of one refit month with five distinct configurations."""
    rng = np.random.default_rng(seed)
    start = np.datetime64(refit.replace(tzinfo=None), "us")
    time = start + (rng.integers(0, 28 * 48, size=n) * np.timedelta64(30, "m"))
    levels = np.sort(rng.uniform(0.0, 1.0, size=(n, N_Q)), axis=1)
    configs = {
        c: np.clip(levels + 0.01 * i, 0.0, paths.QUANTILE_CAP) for i, c in enumerate(paths.CONFIGS)
    }
    y = rng.uniform(0.0, 1.0, size=n)
    y[rng.uniform(size=n) < y_zero_share] = 0.0
    return cal.Rows(
        refit=refit,
        keys=None,
        time=time,
        run_day=(time.astype("datetime64[D]").astype(np.int64) - 1),
        farm=rng.integers(0, 6, size=n),
        lead=rng.uniform(12.0, 347.0, size=n),
        y=y,
        elevation=rng.uniform(5.0, 60.0, size=n),
        spreads=rng.uniform(0.1, 1.0, size=(n, 4)),
        configs=configs,
    )


def test_input_names_are_807s_21_plus_two_indicators() -> None:
    """The calibrator reads 807's 21 inputs and the two indicators, the indicators last."""
    assert cal.N_INPUTS == 23
    assert cal.INPUT_NAMES[-2:] == ("w_missing", "member_share")
    assert cal.INPUT_NAMES[0] == "q50_frac"
    assert cal.INPUT_NAMES[13:17] == ("ghi_sd", "temp_sd", "wind_sd", "pl_sd")


def test_whole_rows_take_the_mean_spread_and_the_indicator() -> None:
    """A whole-run row has w_missing 1, share 0, and the four spreads at the training mean."""
    rows = make_rows(refit=datetime(2025, 1, 1, tzinfo=UTC))
    mean = np.array([0.5, 0.6, 0.7, 0.8])
    names = np.array(["whole", "full", "members10", "members2"] * 100, dtype=object)
    x, q, _, hi = cal.design_rows(rows=rows, names=names, spread_mean=mean)
    assert x.shape == (400, 23)
    whole = names == "whole"
    assert np.allclose(x[whole][:, cal.SPREAD_SLICE], mean)
    assert (x[whole][:, 21] == 1.0).all()
    assert (x[whole][:, 22] == 0.0).all()
    assert np.allclose(x[names == "full"][:, cal.SPREAD_SLICE], rows.spreads[names == "full"])
    assert np.allclose(x[names == "members10"][:, 22], 1.0 - 10 / 51)
    assert (x[names == "members10"][:, 21] == 0.0).all()
    assert np.allclose(q[whole], rows.configs["whole"][whole])
    assert np.allclose(q[names == "members2"], rows.configs["members2"][names == "members2"])
    assert (hi == paths.QUANTILE_CAP).all()


def test_training_design_doubles_the_rows_and_is_deterministic() -> None:
    """Each row appears as the original and as its masked copy; the draw repeats exactly."""
    rows = make_rows(refit=datetime(2025, 1, 1, tzinfo=UTC))
    mean = rows.spreads.mean(axis=0)
    a = cal.training_design(rows=rows, spread_mean=mean, mask_seed=8130)
    b = cal.training_design(rows=rows, spread_mean=mean, mask_seed=8130)
    c = cal.training_design(rows=rows, spread_mean=mean, mask_seed=8131)
    assert a[0].shape == (800, 23)
    assert all(np.array_equal(u, v) for u, v in zip(a, b, strict=True))
    assert not np.array_equal(a[0], c[0])
    assert (a[0][:400, 21] == 0.0).all()
    assert a[0][400:, 21].mean() > 0.2


def test_fold_split_uses_only_earlier_months_before_the_cutoff_and_drops_zero_rows() -> None:
    """The pool holds earlier refit months only, valid before fold minus one day, no zero rows."""
    fold = datetime(2025, 9, 1, tzinfo=UTC)
    months = [
        make_rows(refit=datetime(2025, m, 1, tzinfo=UTC), seed=m, y_zero_share=0.3)
        for m in range(1, 11)
    ]
    train, stop = cal.split_fold(months=months, fold=fold)
    cutoff = np.datetime64((fold - timedelta(days=1)).replace(tzinfo=None), "us")
    for part in (train, stop):
        assert (part.time < cutoff).all()
        assert not ((part.y == 0.0) & (part.elevation >= 5.0)).any()
        assert np.isfinite(part.y).all()
    stop_start = cutoff - np.timedelta64(61, "D")
    assert (train.time < stop_start).all()
    assert (stop.time >= stop_start).all()
    assert train.n > stop.n > 0


def test_fold_split_raises_on_an_empty_pool() -> None:
    """A fold with no earlier month has no pool."""
    with pytest.raises(ValueError, match="pool is empty"):
        cal.split_fold(
            months=[make_rows(refit=datetime(2025, 9, 1, tzinfo=UTC))],
            fold=datetime(2025, 9, 1, tzinfo=UTC),
        )


def test_config_of_mask_maps_each_pattern_to_a_stored_configuration() -> None:
    """Whole-run loss maps to `whole`, a member count to its `members<k>`, the rest to `full`."""
    from e00813_masks import Mask

    mask = Mask(
        w_missing=np.array([True, False, False, False]),
        members=np.array([51, 25, 10, 51]),
    )
    names = cal.config_of_mask(mask=mask)
    assert list(names) == ["whole", "members25", "members10", "full"]
    assert set(names) <= set(paths.CONFIGS)


def test_day_of_year_matches_the_calendar() -> None:
    """January 1 is day 1, and December 31 of a leap year is day 366."""
    t = np.array(
        ["2026-01-01T00:30", "2028-12-31T12:00", "2026-03-01T00:00"], dtype="datetime64[us]"
    )
    assert list(cal.day_of_year(time=t)) == [1, 366, 60]


def test_stage2_scoring_lines_on_a_calibrated_forecast_that_beats_the_fallback() -> None:
    """A narrow forecast near the truth passes J1 and J2; a wide, flat F loses; widths widen."""
    rng = np.random.default_rng(1)
    n = 40_000
    lead = rng.uniform(12.0, 347.0, size=n)
    y = rng.uniform(0.2, 0.8, size=n)
    levels = np.asarray(s1.LEVELS)

    centre = y + 0.05 * rng.standard_normal(n)

    def around(width: float) -> np.ndarray:
        from scipy.stats import norm

        return np.clip(centre[:, None] + width * norm.ppf(levels)[None, :], 0.0, 1.025)

    narrow, wide, f = around(0.05), around(0.06), np.tile(np.linspace(0.0, 1.0, N_Q), (n, 1))
    systems = {
        "cal_whole": wide,
        "cal_full": narrow,
        "A_raw_whole": wide,
        "A_raw_full": narrow,
        "F": f,
    }
    for config in paths.CONFIGS:
        systems.setdefault(f"cal_{config}", wide)
        systems.setdefault(f"A_raw_{config}", wide)
    data = s1.Rows(
        refit=datetime(2025, 9, 1, tzinfo=UTC),
        lead=lead,
        y=y,
        valid_day=rng.integers(0, 60, size=n),
        run_day=rng.integers(0, 60, size=n),
        farm=rng.integers(0, 6, size=n),
        stale_valid=np.ones(n, dtype=bool),
        systems=systems,
    )
    result = score.score_stage2(data=data)
    assert result["label"].startswith("EXPLORATORY")
    assert result["summary"]["J1"]
    assert result["summary"]["J2"]
    assert result["summary"]["J4"]
    ratio = result["width_ratio"]["whole|1-3"]["ratio"]
    assert ratio == pytest.approx(0.06 / 0.05, rel=0.05)
    assert result["calibration_gain"]["whole"]["cal_minus_raw_crps"] == pytest.approx(0.0)


def test_stage2_j4_bound_is_looser_in_the_last_band() -> None:
    """The J4 bound is 1.00 at lead days 1 to 7 and 0.98 at lead days 8 to 14."""
    assert score.J4_BOUND_LATE == 0.98


def test_stage2_refuses_rows_outside_the_lead_days() -> None:
    """A lead of 400 hours is not in lead days 1 to 14."""
    n = 10
    systems = {
        k: np.tile(np.linspace(0, 1, N_Q), (n, 1))
        for k in [f"{p}_{c}" for p in ("cal", "A_raw") for c in paths.CONFIGS] + ["F", "C_full"]
    }
    data = s1.Rows(
        refit=datetime(2025, 9, 1, tzinfo=UTC),
        lead=np.full(n, 400.0),
        y=np.full(n, 0.5),
        valid_day=np.arange(n),
        run_day=np.arange(n),
        farm=np.zeros(n, dtype=int),
        stale_valid=np.ones(n, dtype=bool),
        systems=systems,
    )
    with pytest.raises(AssertionError, match="outside lead days"):
        score.score_stage2(data=data)


def test_december_floor_counts_farms_on_daylight_half_hours() -> None:
    """A farm counts when it holds power on at least half the daylight half-hours from 1 Dec."""
    base = np.datetime64("2026-12-01T09:00", "us")
    times = base + np.arange(10) * np.timedelta64(30, "m")
    farm = np.repeat([0, 1], 10)
    t = np.tile(times, 2)
    observed = np.concatenate([np.ones(10, dtype=bool), np.array([True] * 4 + [False] * 6)])
    n_ok, shares = score.farms_meeting_floor(
        farm=farm, time=t, observed=observed, first=np.datetime64("2026-12-01T00:00", "us")
    )
    assert n_ok == 1
    assert shares == {0: 1.0, 1: 0.4}
    n_none, _ = score.farms_meeting_floor(
        farm=farm,
        time=t,
        observed=np.zeros(20, dtype=bool),
        first=np.datetime64("2026-12-01", "us"),
    )
    assert n_none == 0
