"""Tests of the scoring functions of experiment 813."""

import e00813_score as score
import numpy as np


def test_row_losses_match_the_pinball_definition_and_tails() -> None:
    """A forecast equal to the truth at every level has zero CRPS and sits inside the band."""
    y = np.array([0.3, 0.5])
    q = np.tile(np.sort(np.linspace(0.0, 1.0, 13)), (2, 1))
    loss = score.row_losses(q=q, y=y)
    assert loss["crps"].shape == (2,)
    assert (loss["crps"] > 0).all()
    exact = np.tile(y[:, None], (1, 13))
    assert np.allclose(score.row_losses(q=exact, y=y)["crps"], 0.0)
    assert (loss["inside"] == 1.0).all()


def test_block_bootstrap_of_a_constant_difference_is_degenerate() -> None:
    """A constant paired difference has an interval equal to the point estimate."""
    blocks = np.repeat(np.arange(30), 10)
    point, deciding, report = score.block_bootstrap(
        blocks=blocks, numerator=np.full(300, 0.5), denominator=None
    )
    assert abs(point - 0.5) < 1e-12
    assert abs(deciding[0] - 0.5) < 1e-9
    assert abs(report[1] - 0.5) < 1e-9


def test_block_bootstrap_ratio_interval_brackets_the_point() -> None:
    """The interval of a ratio of sums brackets its point estimate."""
    rng = np.random.default_rng(0)
    blocks = np.repeat(np.arange(60), 20)
    den = rng.uniform(1, 2, size=1200)
    num = den * 1.2 + rng.normal(0, 0.1, size=1200)
    point, deciding, report = score.block_bootstrap(blocks=blocks, numerator=num, denominator=den)
    assert deciding[0] < point < deciding[1]
    assert report[0] >= deciding[0]
    assert report[1] <= deciding[1]


def test_pattern_rows_are_nested_by_cutoff_and_independent_of_the_seed() -> None:
    """Longer cut-offs select fewer rows, and the cells subset depends on the run and farm only."""
    lead = np.tile(np.linspace(12, 347.5, 100), 40)
    run_day = np.repeat(np.arange(20000, 20040), 100).astype(np.int64)
    farm = np.tile(np.arange(100) % 6, 40).astype(np.int64)
    rows = score.pattern_rows(lead=lead, run_day=run_day, farm=farm)
    assert rows["cutoff240"].sum() < rows["cutoff168"].sum() < rows["cutoff96"].sum()
    assert rows["cutoff96"].sum() < rows["whole"].sum()
    assert rows["cells25"].sum() < rows["cells50"].sum() < rows["cells75"].sum()
    again = score.pattern_rows(lead=lead, run_day=run_day, farm=farm)
    assert (again["cells50"] == rows["cells50"]).all()


def test_calibration_error_is_zero_for_a_calibrated_forecast() -> None:
    """The share below each quantile equals its level when the flags have those means."""
    n = 10_000
    rng = np.random.default_rng(1)
    below = (rng.uniform(size=(n, 13)) < score.LEVELS).astype(float)
    assert score.calibration_error(below=below) < 0.02


def test_half_hour_of_labels_the_period_ending_at_half_past_midnight_zero() -> None:
    """The first half-hour of the day, ending at 00:30, is index 0."""
    t = np.array(
        ["2026-01-01T00:30", "2026-01-01T00:00", "2026-01-01T12:00"], dtype="datetime64[m]"
    )
    assert score.half_hour_of(t).tolist() == [0, 47, 23]


def test_stage1_decision_follows_the_verdict_map() -> None:
    """Selection, the tie rule, and the not-supported rule."""
    ok = {"J1": True, "J2": True, "J3": True, "J4": True, "COVERAGE": True}
    bad_j1 = {**ok, "J1": False}
    bad_j4 = {**ok, "J4": False}
    assert score.stage1_decision(passes={"A": ok, "B": ok}, b_wins=False)["arm"] == "A"
    assert score.stage1_decision(passes={"A": ok, "B": ok}, b_wins=True)["arm"] == "B"
    assert score.stage1_decision(passes={"A": bad_j1, "B": ok}, b_wins=False)["arm"] == "B"
    assert score.stage1_decision(passes={"A": bad_j1, "B": bad_j1}, b_wins=False)["outcome"] == (
        "not supported"
    )
    out = score.stage1_decision(passes={"A": bad_j4, "B": bad_j1}, b_wins=False)
    assert out["outcome"] == "stage 2 with failed lines"
    assert out["arm"] == "A"
