# ruff: noqa: D103
"""Experiment 762: unit tests of tests 1, 2, and 4, and the plan's perturbation checks."""

from pathlib import Path

import e00761_core as base  # ty: ignore[unresolved-import]
import e00762_checks as checks
import e00762_core as core
import e00762_gate as gate
import e00762_gsp_report as report
import e00762_gsp_run as run
import numpy as np
import pytest


def test_perturbation_check_a_passes_and_has_power() -> None:
    passes, power = checks.check_a(data=checks.synthetic())
    assert passes
    assert power


def test_perturbation_check_b_passes_and_has_power() -> None:
    passes, power = checks.check_b(data=checks.synthetic())
    assert passes
    assert power


def test_hat_basis_is_one_at_a_knot_and_zero_from_day_five() -> None:
    lead = np.array([0.0, 12.0, 36.0, 48.0, 108.0, 120.0, 132.0, 200.0])
    basis = core.hat_basis(lead_h=lead)
    assert basis[2, 1] == 1.0
    assert np.allclose(basis[3], [0.0, 0.5, 0.5, 0.0, 0.0])
    assert basis[0, 0] == 1.0
    assert basis[4, 4] == 1.0
    assert np.isclose(basis[5, 4], 0.5)
    assert (basis[6:] == 0).all()


def test_fit_hat_weights_recovers_known_weights_within_bounds() -> None:
    generator = np.random.default_rng(0)
    n = 20_000
    lead = generator.uniform(0, 200, n)
    s = generator.normal(0, 0.05, n)
    true_w = np.array([0.6, 0.5, 0.3, 0.1, 0.0])
    e = (core.hat_basis(lead_h=lead) @ true_w) * s + generator.normal(0, 0.005, n)
    valid = np.arange(n, dtype=np.int64)
    fitted = core.fit_hat_weights(lead_h=lead, s=s, e=e, valid_us=valid, cutoff_us=n)
    assert np.allclose(fitted, true_w, atol=0.05)
    assert fitted.min() >= 0
    assert fitted.max() <= 1


def test_fit_hat_weights_clips_an_amplifying_shift_to_one() -> None:
    lead = np.full(500, 12.0)
    s = np.full(500, 0.1)
    s[::2] = -0.1
    fitted = core.fit_hat_weights(
        lead_h=lead, s=s, e=3 * s, valid_us=np.arange(500, dtype=np.int64), cutoff_us=500
    )
    assert fitted[0] == pytest.approx(1.0)


def test_fit_ignores_rows_at_or_after_the_cutoff() -> None:
    lead = np.full(500, 12.0)
    s = np.full(500, 0.1)
    e = 0.05 * np.ones(500)
    valid = np.arange(500, dtype=np.int64)
    e_bad = e.copy()
    e_bad[250:] = 1e9
    a = core.fit_hat_weights(lead_h=lead, s=s, e=e, valid_us=valid, cutoff_us=250)
    b = core.fit_hat_weights(lead_h=lead, s=s, e=e_bad, valid_us=valid, cutoff_us=250)
    assert np.array_equal(a, b)


def test_origin_shift_is_the_mean_of_the_last_72_hours_and_zero_with_few_errors() -> None:
    start = 0
    grid = np.full(2000, np.nan)
    origin = np.array([start + 1000 * core.STEP_US + core.ORIGIN_TO_CUT_US], dtype=np.int64)
    grid[1000 - 143 : 1001] = 0.2
    grid[1001:] = 5.0
    assert core.origin_shifts(grid=grid, grid_start_us=start, origin_us=origin)[0] == pytest.approx(
        0.2
    )
    grid[1000 - 143 : 1000 - 143 + 100] = np.nan
    assert core.origin_shifts(grid=grid, grid_start_us=start, origin_us=origin)[0] == 0.0


def test_stale_shift_reads_the_window_45_days_earlier() -> None:
    start = 0
    grid = np.full(5000, np.nan)
    origin_cell = 4000
    origin = np.array([start + origin_cell * core.STEP_US + core.ORIGIN_TO_CUT_US], dtype=np.int64)
    end = origin_cell - 45 * 48
    grid[end - 143 : end + 1] = -0.3
    stale = core.origin_shifts(
        grid=grid, grid_start_us=start, origin_us=origin, stale_days=core.STALE_DAYS
    )
    assert stale[0] == pytest.approx(-0.3)
    assert core.origin_shifts(grid=grid, grid_start_us=start, origin_us=origin)[0] == 0.0


def test_apply_shift_moves_every_quantile_and_keeps_them_sorted() -> None:
    q = np.sort(np.random.default_rng(1).normal(size=(5, 13)), axis=1)
    lead = np.full(5, 12.0)
    out = core.apply_shift(q=q, lead_h=lead, s=np.full(5, 0.1), w=np.array([0.5, 0, 0, 0, 0]))
    assert np.allclose(out - q, 0.05)
    assert (np.diff(out, axis=1) >= 0).all()
    zero = core.apply_shift(q=q, lead_h=np.full(5, 140.0), s=np.full(5, 0.1), w=np.ones(5))
    assert np.array_equal(zero, q)


def test_blend_weights_pick_the_better_member_and_interpolate_between_centres() -> None:
    generator = np.random.default_rng(2)
    n = 6000
    lead = generator.uniform(0, 336, n)
    y = generator.normal(0.3, 0.05, n)
    spread = np.linspace(-1, 1, 13)[None, :] * 0.05
    good = y[:, None] + spread
    bad = y[:, None] + 0.5 + spread
    valid = np.arange(n, dtype=np.int64)
    weights = core.fit_blend_weights(qa=bad, qb=good, y=y, lead_h=lead, valid_us=valid, cutoff_us=n)
    assert (weights == 1.0).all()
    assert core.better_member(qa=bad, qb=good, y=y, valid_us=valid, cutoff_us=n) == 1
    at = core.blend_weight_at(
        lead_h=np.array([0.0, 36.0, 78.0, 120.0, 300.0]), w=np.array([0.0, 0.5, 1.0])
    )
    assert np.allclose(at, [0.0, 0.0, 0.25, 0.5, 1.0])


def test_blend_weights_stay_zero_with_too_few_earlier_rows() -> None:
    q = np.zeros((10, 13))
    weights = core.fit_blend_weights(
        qa=q, qb=q + 1, y=np.zeros(10), lead_h=np.zeros(10), valid_us=np.arange(10), cutoff_us=10
    )
    assert (weights == 0).all()


def _windows(
    *, origins: int, window: int = base.WINDOW
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    origin = np.repeat(np.arange(origins) * core.DAY_US, window)
    valid = origin + np.tile(np.arange(window) * core.STEP_US, origins)
    q = np.repeat(valid[:, None].astype(float), 13, axis=1)
    return origin, valid, q


def test_partner_rows_find_the_same_valid_time_and_drop_the_last_day() -> None:
    origin, valid, q = _windows(origins=3)
    partner, has = core.partner_rows(origin_us=origin, valid_us=valid, q=q)
    first = origin == 0
    assert not has[first].any()
    second = origin == core.DAY_US
    lead_h = (valid - origin) / core.HOUR_US
    assert np.array_equal(has[second], lead_h[second] < 312)
    assert (has[second].sum()) == 624
    assert np.array_equal(
        partner[second][has[second]][:, 0], valid[second][has[second]].astype(float)
    )


def test_partner_rows_use_the_carried_window_for_the_first_origin() -> None:
    origin, valid, q = _windows(origins=3)
    later = origin >= 2 * core.DAY_US
    carry = core.last_window(origin_us=origin[~later], valid_us=valid[~later], q=q[~later])
    _, has = core.partner_rows(origin_us=origin[later], valid_us=valid[later], q=q[later])
    _, has_carry = core.partner_rows(
        origin_us=origin[later], valid_us=valid[later], q=q[later], carry=carry
    )
    assert not has.any()
    assert has_carry.sum() == 624


def test_partner_rows_skip_a_missing_previous_origin() -> None:
    origin, valid, q = _windows(origins=4)
    keep = origin != core.DAY_US
    _, has = core.partner_rows(origin_us=origin[keep], valid_us=valid[keep], q=q[keep])
    assert has[origin[keep] == 2 * core.DAY_US].sum() == 0
    assert has[origin[keep] == 3 * core.DAY_US].sum() == 624


def test_fit_u_keeps_days_zero_to_two_at_zero_and_chooses_an_informative_partner() -> None:
    generator = np.random.default_rng(3)
    n = 20_000
    lead = generator.uniform(0, 336, n)
    y = generator.normal(0.3, 0.05, n)
    spread = np.linspace(-1, 1, 13)[None, :] * 0.05
    q = (y + generator.normal(0, 0.1, n))[:, None] + spread
    partner = (y + generator.normal(0, 0.1, n))[:, None] + spread
    has = np.ones(n, dtype=bool)
    u = core.fit_u(
        q=q, partner=partner, has=has, y=y, lead_h=lead, valid_us=np.arange(n), cutoff_us=n
    )
    assert (u[:3] == 0).all()
    assert u[3:].mean() > 0.3
    assert u[13] > 0
    assert u.max() <= 0.5


def test_fit_u_repeats_day_12_for_a_last_day_without_partners() -> None:
    generator = np.random.default_rng(3)
    n = 20_000
    lead = generator.uniform(0, 312, n)
    y = generator.normal(0.3, 0.05, n)
    spread = np.linspace(-1, 1, 13)[None, :] * 0.05
    q = (y + generator.normal(0, 0.1, n))[:, None] + spread
    partner = (y + generator.normal(0, 0.1, n))[:, None] + spread
    u = core.fit_u(
        q=q, partner=partner, has=np.ones(n, dtype=bool), y=y, lead_h=lead,
        valid_us=np.arange(n), cutoff_us=n,
    )  # fmt: skip
    assert u[13] == u[12]
    assert u[12] > 0


def test_partner_rows_of_uncut_windows_reach_lead_day_13() -> None:
    longer = base.WINDOW + 12
    origin, valid, q = _windows(origins=3, window=longer)
    partner, has = core.partner_rows(origin_us=origin, valid_us=valid, q=q)
    second = origin == core.DAY_US
    lead_h = (valid - origin) / core.HOUR_US
    assert has[second].sum() == longer - 48
    assert np.array_equal(has[second], lead_h[second] < 336 + 6 - 24)
    assert (lead_h[second][has[second]] >= 312).any()
    assert np.array_equal(
        partner[second][has[second]][:, 0], valid[second][has[second]].astype(float)
    )


def test_u_at_is_zero_through_lead_day_two_and_continuous() -> None:
    u = np.zeros(14)
    u[3:] = 0.4
    lead = np.array([0.0, 60.0, 72.0, 84.0, 330.0])
    out = core.u_at(lead_h=lead, u=u)
    assert np.allclose(out, [0.0, 0.0, 0.2, 0.4, 0.4])


def test_blend_previous_leaves_rows_without_a_partner_unchanged() -> None:
    q = np.ones((4, 13))
    partner = np.full((4, 13), np.nan)
    partner[:2] = 3.0
    has = np.array([True, True, False, False])
    out = core.blend_previous(q=q, partner=partner, has=has, u_row=np.full(4, 0.5))
    assert np.allclose(out[:2], 2.0)
    assert np.array_equal(out[2:], q[2:])


def test_issue_changes_are_in_points_of_capacity() -> None:
    q = np.zeros((3, 13))
    partner = np.zeros((3, 13))
    partner[:, core.Q50] = 0.01
    has = np.array([True, False, True])
    assert np.allclose(core.issue_changes(q=q, partner=partner, has=has), [1.0, 1.0])


def test_test_verdicts_follow_the_plans_rows() -> None:
    def verdict(**kwargs: object) -> tuple[str, str]:
        args = {
            "gates_ok": True, "reading": "gain", "e2_ok": True, "sealed_point": -0.02,
            "collapsed_": False, "has_sealed_readout": True,
        }  # fmt: skip
        return report.test_verdict(**{**args, **kwargs})  # ty: ignore[invalid-argument-type]

    assert verdict() == ("supported", "supported")
    assert verdict(sealed_point=None) == ("pending", "development: gain")
    assert verdict(sealed_point=0.01) == ("partly supported", "partly supported")
    assert verdict(reading="small gain", sealed_point=None) == (
        "partly supported", "partly supported",
    )  # fmt: skip
    assert verdict(e2_ok=False, sealed_point=None)[0] == "partly supported"
    assert verdict(has_sealed_readout=False, sealed_point=None) == (
        "partly supported", "supported, unconfirmed, no port",
    )  # fmt: skip
    assert verdict(reading="no gain")[0] == "not supported"
    assert verdict(collapsed_=True, has_sealed_readout=False)[0] == "not supported"
    assert verdict(gates_ok=False, reading="harm")[0] == "invalid"


def test_the_experiment_verdict_is_pending_while_a_test_is_pending() -> None:
    pending = {
        "test_1": ("pending", "development: gain"),
        "test_2": ("partly supported", "supported, unconfirmed, no port"),
        "test_4": ("supported", "supported"),
    }
    assert report.experiment_verdict(verdicts=pending) == "pending"
    done = {**pending, "test_1": ("supported", "supported")}
    assert report.experiment_verdict(verdicts=done) == "supported"
    invalid = {**pending, "test_4": ("invalid", "invalid")}
    assert report.experiment_verdict(verdicts=invalid) == "invalid"


def test_the_marker_gate_needs_an_ancestor_commit_a_report_and_a_written_up_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code_dir = Path(__file__).resolve().parent
    head = gate.subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=code_dir, capture_output=True, text=True, check=True
    ).stdout.strip()
    marker = tmp_path / "marker.txt"
    marker.write_text(f"{head} development verdict\n")
    report_file = tmp_path / "verdict.json"
    with pytest.raises(gate.GateError, match="does not exist"):
        gate.require_marker_commit(marker=marker, code_dir=code_dir, report_file=report_file)
    report_file.write_text("{}")
    monkeypatch.setattr(gate, "result_text_at", lambda **_: "status: planned\n")
    with pytest.raises(gate.GateError, match="planned"):
        gate.require_marker_commit(marker=marker, code_dir=code_dir, report_file=report_file)
    monkeypatch.setattr(gate, "result_text_at", lambda **_: "status: complete\n")
    assert (
        gate.require_marker_commit(marker=marker, code_dir=code_dir, report_file=report_file)
        == head
    )


def test_the_sealed_block_refuses_without_a_valid_marker(tmp_path: Path) -> None:
    with pytest.raises(run.GateError):
        run.require_dev_marker(marker=None)
    with pytest.raises(run.GateError):
        run.require_dev_marker(marker=tmp_path / "missing.txt")
    bad = tmp_path / "bad.txt"
    bad.write_text("not-a-hash\n")
    with pytest.raises(run.GateError):
        run.require_dev_marker(marker=bad)
    unknown = tmp_path / "unknown.txt"
    unknown.write_text("0" * 40 + "\n")
    with pytest.raises(run.GateError):
        run.require_dev_marker(marker=unknown)


def test_contrast_records_sum_the_crps_difference_by_lead_window() -> None:
    y = np.zeros(4)
    lead = np.array([10.0, 30.0, 100.0, 200.0])
    narrow = np.zeros((4, 13)) + np.linspace(-0.01, 0.01, 13)
    wide = np.zeros((4, 13)) + np.linspace(-0.1, 0.1, 13)
    records = run.contrast_records(
        arms={"A": wide, "B": narrow}, pairs=(("A", "B"),), y=y, lead_h=lead, extra=None,
        label={"series": 28},
    )  # fmt: skip
    by_window = {r["window"]: r for r in records}
    assert by_window["all"]["rows"] == 4
    assert by_window["d0_1"]["rows"] == 1
    assert by_window["E1"]["rows"] == 2
    assert by_window["all"]["diff_sum"] > 0
    covered = run.contrast_records(
        arms={"A": wide, "B": narrow}, pairs=(("A", "B"),), y=y, lead_h=lead,
        extra=np.array([False, False, True, True]), label={},
    )  # fmt: skip
    assert {r["window"]: r for r in covered}["all"]["rows"] == 2
