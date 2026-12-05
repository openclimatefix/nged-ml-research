# ruff: noqa: E402, E501
"""Experiment 756: tests of the pure readings in `e00756_prints.py` on tiny synthetic frames."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _folder in [HERE, *sorted(HERE.parent.glob("0*/"))]:
    if str(_folder) not in sys.path:
        sys.path.append(str(_folder))

import e00756_prints as prints
import numpy as np
import polars as pl
import pytest


def test_best_pass_summary_counts_first_pass_and_cap_hits() -> None:
    """Stage 3 first-pass fits and cap hits are counted per arm."""
    rows = [
        {"arm": "M0", "fold": "2025-11", "seed": s, "stage": st, "passes": 10, "best_pass": bp,
         "cap_hit": hit}
        for s, st, bp, hit in [(0, 1, 5, False), (0, 3, 1, False), (1, 1, 7, False), (1, 3, 4, True)]
    ]  # fmt: skip
    out = prints.best_pass_summary(records=pl.DataFrame(rows))
    stage3 = out["stage3_first"].row(0, named=True)
    assert stage3["stage3_fits"] == 2
    assert stage3["stage3_stored_first_pass"] == 1
    assert stage3["any_cap_hit_in_stage3"]
    assert out["per_fit"].height == 2


def test_follow_tables_average_over_signs() -> None:
    """The follow share is the mean over signs, and arms outside M0 and M1 are dropped."""
    base = {"fold": "2026-01", "seed": 0, "time_series_id": 28, "lead_day": 1, "ideal": 1.0,
            "origins": 3, "onset_age_days": 2, "kind": "persistent"}  # fmt: skip
    follow = pl.DataFrame(
        [
            {**base, "arm": "M0", "sign": 1, "follow_share": 0.2},
            {**base, "arm": "M0", "sign": -1, "follow_share": 0.4},
            {**base, "arm": "M2", "sign": 1, "follow_share": 0.9},
        ]
    )
    persistent, temporary = prints.follow_tables(follow=follow)
    assert persistent.height == 1
    assert persistent["mean_follow_share"][0] == pytest.approx(0.3)
    assert temporary.is_empty()


def test_median_abs_change_in_points() -> None:
    """The change is reported in points of capacity."""
    out = prints.median_abs_change(
        arm_q50=np.array([0.10, 0.20, 0.30]), control_q50=np.array([0.11, 0.20, 0.35])
    )
    assert out["median_abs_change"] == pytest.approx(1.0)
    assert out["rows"] == 3.0


def test_month_differences_leave_one_month_out() -> None:
    """The leave-one-month-out point drops that month's sum and rows."""
    keys = ["time_series_id", "power_fcst_init_time", "valid_time", "month"]
    rows = []
    for month, delta in [("2025-11", 1.0), ("2025-12", 3.0)]:
        for model, crps in [("R_avg", 10.0), ("M0_avg", 10.0 + delta)]:
            rows.append(
                {"time_series_id": 28, "power_fcst_init_time": 0, "valid_time": 0,
                 "month": month, "model": model, "crps13": crps}
            )  # fmt: skip
    out = prints.month_differences(frame=pl.DataFrame(rows), series=28)
    c0 = out.filter(pl.col("contrast") == "C0").sort("month")
    assert keys[3] == "month"
    assert c0["month_difference"].to_list() == [1.0, 3.0]
    assert c0["lomo_min"][0] == pytest.approx(1.0)
    assert c0["lomo_max"][0] == pytest.approx(3.0)
    assert c0["all_months_point"][0] == pytest.approx(2.0)
