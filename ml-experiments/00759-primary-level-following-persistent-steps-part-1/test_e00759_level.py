# ruff: noqa: E501, E402, D103
"""Experiment 759: CPU tests of the numpy pieces (`e00759_level.py`), the stats, and the verdict rule.

The tests read no stored forecast, import no `torch`, and fit nothing.
"""

import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
# pytest leaves the experiment folders off `sys.path`: add this folder and every earlier one.
for _folder in [HERE, *sorted(HERE.parent.glob("0*/"))]:
    if str(_folder) not in sys.path:
        sys.path.append(str(_folder))

import e00759_common as paths
import e00759_level as level
import e00759_stats as st
import numpy as np
import pytest

N_PRIMARIES = 4
N_ORIGINS = 300
PER_RUN = 6
DAY = 48


def make_rows(*, seed: int = 0) -> dict[str, np.ndarray]:
    """Return a synthetic set of training rows: every (Primary, origin) holds `PER_RUN` rows."""
    primary = np.repeat(np.arange(N_PRIMARIES), N_ORIGINS * PER_RUN)
    origin_day = np.tile(np.repeat(np.arange(N_ORIGINS), PER_RUN), N_PRIMARIES) + 30
    origin = origin_day * DAY
    lead = np.tile(np.arange(PER_RUN), N_PRIMARIES * N_ORIGINS) * 7 + DAY + 3
    vidx = origin + lead
    day = vidx - DAY * (1 + (lead - 1) // DAY + 1)
    week = day - 6 * DAY
    day = np.minimum(day, origin - paths.CAP_STEPS)
    week = np.minimum(week, origin - paths.CAP_STEPS)
    rng = np.random.default_rng(seed)
    return {
        "primary": primary.astype(np.int64),
        "origin_idx": origin.astype(np.int64),
        "day_idx": day.astype(np.int64),
        "week_idx": week.astype(np.int64),
        "day_visible": rng.random(len(primary)) > 0.1,
        "week_visible": rng.random(len(primary)) > 0.1,
        "is_val": np.zeros(len(primary), dtype=bool),
    }


@pytest.fixture(scope="module")
def rows() -> dict[str, np.ndarray]:
    return make_rows()


@pytest.fixture(scope="module")
def table(rows: dict[str, np.ndarray]) -> level.RunTable:
    return level.build_run_table(**rows)


def shifts_of(
    *, rows: dict[str, np.ndarray], table: level.RunTable, draw: level.EpochDraw
) -> level.RowShifts:
    n = len(rows["primary"])
    return level.row_shifts(
        table=table, draw=draw, day_idx=rows["day_idx"], week_idx=rows["week_idx"],
        day_visible=rows["day_visible"], week_visible=rows["week_visible"], is_val=rows["is_val"],
        lag_std=np.array([2.0, 4.0]), target_std=np.full(n, 5.0),
    )  # fmt: skip


# --- the mid-day-onset oracle for the copied share ---------------------------------------------


def test_copied_share_oracle_mid_day_onset() -> None:
    """The bank's mask equals the rows whose day lag truly moved, and a forecast copying 0.4 reads 0.4."""
    pytest.importorskip("torch")  # e00759_bankp imports torch at module level
    from datetime import UTC, datetime
    from types import SimpleNamespace

    import e00759_bankp as bankp

    grid_start = datetime(2019, 9, 1, tzinfo=UTC)
    step_us = 1_800_000_000
    fake = SimpleNamespace(
        c=SimpleNamespace(
            us=lambda *, t: int(t.timestamp() * 1e6),
            prep422=SimpleNamespace(
                GRID_START_US=int(grid_start.timestamp() * 1e6), STEP_US=step_us
            ),
        )
    )
    onset = bankp.onset_index(e=fake, month="2025-11")
    expected = (datetime(2025, 11, paths.BANK_ONSET_DAY, 13, 30, tzinfo=UTC) - grid_start) // (
        datetime(2019, 9, 1, 0, 30, tzinfo=UTC) - grid_start
    )
    assert onset == expected
    assert onset % DAY == 27  # 13:30 UTC is the 28th half-hour of the day

    rng = np.random.default_rng(1)
    clean = rng.uniform(0.2, 0.8, size=(3, onset + 10 * DAY))
    depths = bankp.pass_depths(pass_index=0, n_primaries=3) * np.array([1.0, -1.0, 1.0])
    fixed = bankp.stepped_clean(clean=clean, onset=onset, depths=depths)

    # explicit rows: 13:00 on the onset day (one half-hour early), 13:30 (the onset), and later lags
    primary = np.array([0, 0, 1, 1, 2, 2, 0, 1])
    day_idx = np.array(
        [onset - 1, onset, onset - 1, onset, onset - DAY, onset + 1, onset + DAY, onset + 3 * DAY]
    )
    true_shift = fixed[primary, day_idx] - clean[primary, day_idx]
    mask = level.day_shifted_mask(
        day_idx=day_idx, day_visible=np.ones(len(day_idx), dtype=bool), onset_idx=onset
    )
    assert np.array_equal(mask, true_shift != 0)
    assert mask.tolist() == [False, True, False, True, False, True, True, True]
    late = level.day_shifted_mask(
        day_idx=day_idx, day_visible=np.ones(len(day_idx), dtype=bool), onset_idx=onset + 1
    )
    assert not late[1], "a mask one half-hour late drops the 13:30 rows"
    hidden = level.day_shifted_mask(day_idx=day_idx, day_visible=~mask, onset_idx=onset)
    assert not hidden.any(), "a lag that is not visible is never shifted"

    # a forecast that copies 0.4 of the true shift reads 0.4, with signs of both kinds in the rows
    n = 4000
    p = rng.integers(0, 3, size=n)
    idx = rng.integers(onset - 2 * DAY, onset + 6 * DAY, size=n)
    shift = fixed[p, idx] - clean[p, idx]
    rows_in = level.day_shifted_mask(
        day_idx=idx, day_visible=np.ones(n, dtype=bool), onset_idx=onset
    )
    assert np.array_equal(rows_in, shift != 0)
    assert (shift > 0).any()
    assert (shift < 0).any()
    change = np.where(
        rows_in, 0.4 * shift, rng.normal(0.0, 0.01, size=n)
    )  # unshifted rows move by noise
    assert level.copied_share(change=change, shift=shift, mask=rows_in) == pytest.approx(
        0.4, abs=1e-9
    )
    # without a mask the slope is the same: an unshifted row has shift 0, so it adds nothing to either sum
    assert level.copied_share(change=change, shift=shift) == pytest.approx(0.4, abs=1e-9)
    # reading the change over every row against the mean depth dilutes the share: it is not the slope
    assert abs(float(change.mean() / np.abs(shift[rows_in]).mean()) - 0.4) > 0.05


def test_stored_p0_models_resolve_to_experiment_754(monkeypatch: pytest.MonkeyPatch) -> None:
    """P0 at a reused refit reads experiment 754's saved models when the gate used its files."""
    monkeypatch.setattr(paths, "use_stored_p0", lambda: True)
    assert paths.reads_stored_models(arm="P0", refit="2026-04")
    assert not paths.reads_stored_models(arm="P1", refit="2026-04")
    assert not paths.reads_stored_models(arm="P0", refit="2024-11")
    path = paths.stored_754_model_path(tag="P5", refit="2026-04", day=3, seed=1)
    assert path == paths.D754 / "arms" / "k1_5w_sp1" / "work" / "models" / "P5" / "2026-04_d3_s1.pt"
    monkeypatch.setattr(paths, "use_stored_p0", lambda: False)
    assert not paths.reads_stored_models(arm="P0", refit="2026-04")


def test_copied_share_nan_without_shift() -> None:
    assert np.isnan(level.copied_share(change=np.zeros(3), shift=np.zeros(3)))


# --- step drawing -------------------------------------------------------------------------------


def test_injected_share_depth_and_sign(table: level.RunTable) -> None:
    draws = [
        level.draw_epoch(
            table=table, rng=np.random.default_rng([0, 1, e, paths.STEP_SEED_TAG]), placebo_rng=None
        )
        for e in range(40)
    ]
    share = np.mean([d.inject.sum() / (table.counts > 0).sum() for d in draws])
    assert share == pytest.approx(paths.STEP_PROB, abs=0.01)
    depth = np.concatenate([np.abs(d.share[d.inject]) for d in draws])
    low, high = paths.STEP_DEPTH
    assert depth.min() >= low
    assert depth.max() <= high
    assert depth.mean() == pytest.approx((low + high) / 2, abs=0.005)
    signs = np.concatenate([np.sign(d.share[d.inject]) for d in draws])
    assert abs(float(signs.mean())) < 0.03


def test_onsets_are_visible_lag_times(table: level.RunTable) -> None:
    draw = level.draw_epoch(table=table, rng=np.random.default_rng(3), placebo_rng=None)
    runs = np.flatnonzero(draw.inject)
    keys = (runs << paths.TIME_KEY_SHIFT) | draw.onset[runs]
    assert np.isin(keys, table.time_keys).all()
    assert (draw.onset[~draw.inject] == -1).all()


def test_no_injection_without_visible_lags(rows: dict[str, np.ndarray]) -> None:
    blind = dict(
        rows,
        day_visible=np.zeros_like(rows["day_visible"]),
        week_visible=np.zeros_like(rows["week_visible"]),
    )
    blind_table = level.build_run_table(**blind)
    draw = level.draw_epoch(table=blind_table, rng=np.random.default_rng(0), placebo_rng=None)
    assert not draw.inject.any()


def test_p1_and_p1p_share_the_lag_step_and_the_placebo_target_is_independent(
    table: level.RunTable,
) -> None:
    linked = level.draw_epoch(
        table=table, rng=np.random.default_rng(5), placebo_rng=None, kind="linked"
    )
    placebo = level.draw_epoch(
        table=table,
        rng=np.random.default_rng(5),
        placebo_rng=np.random.default_rng(6),
        kind="placebo",
    )
    lag_only = level.draw_epoch(
        table=table, rng=np.random.default_rng(5), placebo_rng=None, kind="lag_only"
    )
    for other in (placebo, lag_only):
        assert np.array_equal(linked.inject, other.inject)
        assert np.array_equal(linked.onset, other.onset)
        assert np.array_equal(linked.share, other.share)
    assert np.array_equal(linked.target_share, linked.share)
    assert not lag_only.target_share.any()
    both = linked.inject
    correlation = float(np.corrcoef(placebo.target_share[both], linked.share[both])[0, 1])
    assert abs(correlation) < 0.1
    assert (placebo.target_share[~both] == 0).all()


def test_placebo_needs_its_generator(table: level.RunTable) -> None:
    with pytest.raises(ValueError, match="placebo generator"):
        level.draw_epoch(
            table=table, rng=np.random.default_rng(0), placebo_rng=None, kind="placebo"
        )


# --- row shifts ---------------------------------------------------------------------------------


def test_row_shifts_follow_the_onset_and_scaling(
    rows: dict[str, np.ndarray], table: level.RunTable
) -> None:
    draw = level.draw_epoch(table=table, rng=np.random.default_rng(8), placebo_rng=None)
    shifts = shifts_of(rows=rows, table=table, draw=draw)
    run = table.run_of_row
    active = draw.inject[run]
    # rows of runs with no step are untouched
    assert not shifts.add_day[~active].any()
    assert not shifts.add_week[~active].any()
    assert not shifts.add_z[~active].any()
    # an injected run's target moves on every row by share / target_std
    assert np.allclose(shifts.add_z[active], draw.share[run][active] / 5.0, atol=1e-6)
    # the day lag moves by share / lag_std[0] only when visible and at or after the onset
    expect_day = active & rows["day_visible"] & (rows["day_idx"] >= draw.onset[run])
    assert np.array_equal(shifts.add_day != 0, expect_day)
    assert np.allclose(shifts.add_day[expect_day], draw.share[run][expect_day] / 2.0, atol=1e-6)
    expect_week = active & rows["week_visible"] & (rows["week_idx"] >= draw.onset[run])
    assert np.array_equal(shifts.add_week != 0, expect_week)
    assert np.allclose(shifts.add_week[expect_week], draw.share[run][expect_week] / 4.0, atol=1e-6)


def test_row_shifts_reject_a_late_onset(rows: dict[str, np.ndarray], table: level.RunTable) -> None:
    draw = level.draw_epoch(table=table, rng=np.random.default_rng(8), placebo_rng=None)
    late = level.EpochDraw(
        inject=draw.inject,
        onset=np.where(draw.inject, table.run_origin_idx - 10, -1),
        share=draw.share,
        target_share=draw.target_share,
    )
    with pytest.raises(AssertionError):
        shifts_of(rows=rows, table=table, draw=late)


def test_validation_rows_are_never_shifted(rows: dict[str, np.ndarray]) -> None:
    val = np.zeros(len(rows["primary"]), dtype=bool)
    val[::5] = True
    with_val = dict(rows, is_val=val)
    tab = level.build_run_table(**with_val)
    draw = level.draw_epoch(table=tab, rng=np.random.default_rng(2), placebo_rng=None)
    shifts = shifts_of(rows=with_val, table=tab, draw=draw)
    assert not shifts.add_day[val].any()
    assert not shifts.add_week[val].any()
    assert not shifts.add_z[val].any()
    assert (tab.run_of_row[val] == -1).all()


def test_epoch_statistics(rows: dict[str, np.ndarray], table: level.RunTable) -> None:
    draw = level.draw_epoch(table=table, rng=np.random.default_rng(4), placebo_rng=None)
    stats = level.epoch_statistics(
        table=table, draw=draw, shifts=shifts_of(rows=rows, table=table, draw=draw)
    )
    assert stats["injected_run_share"] == pytest.approx(0.3, abs=0.05)
    assert 0.03 <= stats["mean_abs_share"] <= 0.30
    assert 0 < stats["share_rows_day_shifted"] <= 1
    assert stats["share_rows_target_shifted"] == pytest.approx(
        stats["injected_run_share"], abs=0.05
    )


# --- lag patterns -------------------------------------------------------------------------------


def test_lag_patterns_and_overlap() -> None:
    day = np.array([1, 1, 0, 1, 0], dtype=bool)
    week = np.array([0, 1, 1, 1, 0], dtype=bool)
    patterns = level.lag_patterns(day_shifted=day, week_shifted=week)
    assert patterns == {"day only": 0.25, "week only": 0.25, "both": 0.5}
    assert (
        level.pattern_overlap(
            persistent=patterns, temporary={"day only": 1.0, "week only": 0.0, "both": 0.0}
        )
        == 0.25
    )
    assert level.pattern_overlap(
        persistent=patterns, temporary={"day only": 0.5, "week only": 0.3, "both": 0.2}
    ) == pytest.approx(1.0)
    assert sum(level.lag_patterns(day_shifted=~day, week_shifted=~week).values()) == pytest.approx(
        1.0
    )
    assert level.lag_patterns(day_shifted=day & False, week_shifted=week & False) == dict.fromkeys(
        level.LAG_PATTERNS, 0.0
    )


# --- recalibration map --------------------------------------------------------------------------


def test_calibrated_forecast_maps_to_identity() -> None:
    rng = np.random.default_rng(0)
    n = 40_000
    y = rng.normal(0.0, 1.0, n)
    q50 = np.zeros(n)
    q05 = np.full(n, -1.6449)
    q95 = np.full(n, 1.6449)
    shift, spread = level.fit_map(y=y, q05=q05, q50=q50, q95=q95)
    assert shift == pytest.approx(0.0, abs=0.02)
    assert spread == pytest.approx(1.0, abs=0.03)


def test_map_corrects_a_biased_narrow_forecast() -> None:
    rng = np.random.default_rng(1)
    n = 40_000
    y = rng.normal(0.5, 2.0, n)
    q50, q05, q95 = np.zeros(n), np.full(n, -1.0), np.full(n, 1.0)
    shift, spread = level.fit_map(y=y, q05=q05, q50=q50, q95=q95)
    assert shift == pytest.approx(0.5, abs=0.05)
    assert spread > 2.0
    q = np.tile(np.linspace(-1, 1, 11), (5, 1))
    mapped = level.apply_map(q=q, shift=shift, spread=spread)
    assert (np.diff(mapped, axis=1) >= 0).all()
    assert level.fit_map(y=np.array([]), q05=np.array([]), q50=np.array([]), q95=np.array([])) == (
        0.0,
        1.0,
    )


def test_recalibration_reads_no_row_at_or_after_the_cutoff() -> None:
    rng = np.random.default_rng(2)
    n = 1000
    valid = np.arange(n, dtype=np.int64)
    y = rng.normal(size=n)
    q50, q05, q95 = np.zeros(n), np.full(n, -1.6), np.full(n, 1.6)
    cut = 600
    base = level.fit_from_history(valid_us=valid, y=y, q05=q05, q50=q50, q95=q95, cutoff_us=cut)
    poisoned = y.copy()
    poisoned[cut:] += 1e6
    assert (
        level.fit_from_history(valid_us=valid, y=poisoned, q05=q05, q50=q50, q95=q95, cutoff_us=cut)
        == base
    )


# --- the M2 input -------------------------------------------------------------------------------


def test_night_mask_and_delta_input() -> None:
    ends = np.array([22 * 60, 22 * 60 + 30, 0, 3 * 60, 3 * 60 + 30, 12 * 60]) * level.MINUTE_US
    assert level.night_mask(token_end_us=ends).tolist() == [False, True, True, True, False, False]
    power = np.zeros((1, 14, 48))
    power[0, :2] = 1.0
    visible = np.ones((1, 14, 48), dtype=bool)
    night = np.zeros((1, 14, 48), dtype=bool)
    night[:, :, :10] = True
    delta, flag = level.delta_input_np(hist_power=power, hist_visible=visible, night=night)
    assert flag[0] == 0
    assert delta[0] == pytest.approx(1.0 - 2 / 14)
    delta, flag = level.delta_input_np(hist_power=power, hist_visible=visible & False, night=night)
    assert flag[0] == 1
    assert delta[0] == 0


# --- the statistics and the verdict -------------------------------------------------------------


def test_seed_variance_matches_the_jackknife_formula() -> None:
    jack = np.array([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
    inp = st.ContrastInput(totals=np.array([2.0, 2.0]), counts=np.array([2.0, 2.0]), jack=jack)
    theta = np.array([2.0, 4.0, 6.0]) / 4.0
    expected = (3 - 1) / 3 * ((theta - theta.mean()) ** 2).sum()
    assert st.seed_variance(inp=inp) == pytest.approx(expected)


def test_inflated_interval_is_never_narrower() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        totals = rng.normal(-1.0, 1.0, 8)
        inp = st.ContrastInput(
            totals=totals,
            counts=np.full(8, 100.0),
            jack=rng.normal(size=(8, 10)),
        )
        result = st.paired_contrast(
            inp=inp, draws=st.month_block_draws(n_refits=8, resamples=500), with_blocks=False
        )
        assert result["half_inflated"] >= result["half"]
        assert result["lower_inflated"] <= result["lower"]
        assert result["upper_inflated"] >= result["upper"]
        assert result["half"] > 0


def test_holm_intervals_are_wider_than_unadjusted_and_ordered() -> None:
    out = st.holm_intervals(points=[-0.5, -0.1, 0.0], standard_errors=[0.1, 0.1, 0.1])
    assert (
        out[0]["p_holm"] <= out[1]["p_holm"] <= out[2]["p_holm"]
        or out[2]["p_holm"] >= out[0]["p_holm"]
    )
    assert out[0]["upper"] - out[0]["lower"] >= 2 * 1.96 * 0.1 - 1e-9
    assert all(0 <= r["p_holm"] <= 1 for r in out)


def test_noise_check_boundary() -> None:
    limit = paths.NOISE_WIDTH_LIMIT
    assert not st.noise_check(width_p1p=10.0 + limit - 0.01, width_p1=10.0)["confounded"]
    assert st.noise_check(width_p1p=10.0 + limit + 0.01, width_p1=10.0)["confounded"]
    assert st.noise_check(width_p1p=9.0, width_p1=10.0)["difference"] == pytest.approx(-1.0)


def iv(point: float, half: float = 0.1) -> st.Interval:
    return st.Interval(point=point, lower=point - half, upper=point + half)


BASE: dict[str, Any] = {
    "l1": iv(-0.2), "l2": iv(-0.1, 0.2), "l3": iv(-0.1), "confounded": False,
    "sealed_l1": -0.1, "sealed_l2": -0.1, "max_primary_point": 0.0,
}  # fmt: skip


def verdict_of(**changes: Any) -> tuple[int, str]:
    """Return the verdict row of `BASE` with some arguments changed."""
    kwargs: dict[str, Any] = BASE | changes
    return st.verdict_row(**kwargs)


@pytest.mark.parametrize(
    ("changes", "row"),
    [
        ({"gate_failed": True}, 1),
        ({"futility": True}, 2),
        ({"l1": iv(0.5)}, 3),
        ({"l1": iv(0.0, 0.2), "l2": iv(0.5)}, 4),
        ({}, 5),
        ({"l1": iv(-0.2 / 10, 0.01), "l3": iv(-0.1)}, 6),
        ({"l3": iv(0.05)}, 7),
        ({"confounded": True}, 7),
        ({"l1": iv(0.0, 0.2), "l2": iv(-0.3, 0.1)}, 8),
        ({"max_primary_point": 0.2}, 9),
        ({"l1": iv(0.0, 0.03), "l2": iv(0.0, 0.03), "sealed_l1": 0.1}, 10),
        ({"l1": iv(0.0, 0.5), "l2": iv(0.0, 0.5), "sealed_l1": 0.1}, 11),
    ],
)
def test_verdict_rows(changes: dict, row: int) -> None:
    got, _ = verdict_of(**changes)
    assert got == row, (changes, got)


def test_verdict_row_7_labels_and_property() -> None:
    _, label = verdict_of(confounded=True)
    assert st.LABEL_CONFOUNDED in label
    _, label = verdict_of(l3=iv(0.05))
    assert st.LABEL_ROBUSTNESS in label
    rng = np.random.default_rng(0)
    for _ in range(500):
        kwargs: dict[str, Any] = {
            "l1": iv(rng.normal(0, 0.3), rng.uniform(0.01, 0.3)),
            "l2": iv(rng.normal(0, 0.3), rng.uniform(0.01, 0.3)),
            "l3": iv(rng.normal(0, 0.3), rng.uniform(0.01, 0.3)),
            "confounded": bool(rng.random() < 0.3),
            "sealed_l1": float(rng.normal()),
            "sealed_l2": float(rng.normal()),
            "max_primary_point": float(rng.normal(0, 0.1)),
            "futility": bool(rng.random() < 0.1),
        }
        conditions = st.verdict_conditions(**kwargs)
        assert conditions[-1] is True
        row, _ = st.verdict_row(**kwargs)
        assert row == conditions.index(True) + 1
        assert 1 <= row <= 11


def test_month_block_se_is_positive_and_deterministic() -> None:
    inp = st.ContrastInput(
        totals=np.array([-1.0, -2.0, -1.5, -0.5]), counts=np.full(4, 10.0), jack=np.zeros((4, 3))
    )
    draws = st.month_block_draws(n_refits=4, resamples=200)
    assert st.month_block_se(inp=inp, draws=draws) > 0
    assert st.month_block_se(inp=inp, draws=draws) == st.month_block_se(
        inp=inp, draws=st.month_block_draws(n_refits=4, resamples=200)
    )
