"""Synthetic checks of experiment 814's masks, climatology, inputs, scenarios, and verdict map.

Runs on the CPU with no data: `PYTHONPATH=<the 00666, 00811, and 00814 folders> python
e00814_selfcheck.py`. It prints "selfcheck passed" or raises.
"""

import os
from datetime import UTC, datetime, timedelta

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_wind_fit as old  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00814_masking as masking
import e00814_scoring as scoring
import numpy as np
import polars as pl

REFIT = datetime(2027, 1, 1, tzinfo=UTC)


def synthetic_frame(*, days: int = 800) -> pl.DataFrame:
    """Return cases for two farms: a run a day, leads to 339 h, with random weather columns."""
    rng = np.random.default_rng(0)
    start = datetime(2024, 4, 1, 9, tzinfo=UTC)
    pieces = []
    for site in ("W1", "W2"):
        for d in range(days):
            stamp = start + timedelta(days=d)
            leads = np.arange(3.0, 339.0, 0.5)  # lead from the stamp, in hours
            n = len(leads)
            cols = {name: rng.normal(size=n) + (d // 365) for name in old.WEATHER}
            pieces.append(
                pl.DataFrame(
                    {
                        "site": [site] * n,
                        "power_fcst_init_time": [stamp] * n,
                        "valid_time": [stamp + timedelta(hours=float(h)) for h in leads],
                        "lead_hours": leads,
                        **cols,
                    }
                ).with_columns(pl.col("power_fcst_init_time").dt.cast_time_unit("us"))
            )
    return pl.concat(pieces)


def main() -> None:  # noqa: PLR0915 - a list of checks
    """Run every check."""
    frame = synthetic_frame()
    sites = ["W1", "W2"]
    # masks: same seed same mask; a run is one pattern; cut-off rows are the late leads
    m1 = masking.draw_masks(frame=frame, seed=1)
    assert (m1 == masking.draw_masks(frame=frame, seed=1)).all()
    assert (m1 != masking.draw_masks(frame=frame, seed=2)).any()
    lead = masking.lead_run_hours(frame=frame)
    runs = frame["power_fcst_init_time"].dt.epoch("s").to_numpy()
    for run in np.unique(runs)[:50]:
        sel = runs == run
        mask, leads = m1[sel], lead[sel]
        if mask.any() and not mask.all():
            assert leads[mask].min() > leads[~mask].max()
    share = m1.mean()
    assert 0.2 < share < 0.8, share
    # climatology leaves out a year, and the cells are finite
    train = frame
    full = masking.build_climatology(train=train, sites=sites, leave_out_year=None, refit=REFIT)
    loyo = masking.build_climatology(train=train, sites=sites, leave_out_year=2025, refit=REFIT)
    assert np.isfinite(full.mean).all()
    assert np.isfinite(loyo.std).all()
    assert not np.allclose(full.mean, loyo.mean)
    # inputs: unmasked rows unchanged; masked rows replaced; indicator column; arm B spread columns
    fill = np.zeros(masking.COLUMNS)
    base_x = old.design(frame=frame, sites=sites)
    mask = m1
    xa = masking.design(frame=frame, sites=sites, arm="A", masked=mask, fill=fill, clim=None)
    assert xa.shape[1] == base_x.shape[1] + 1
    assert np.allclose(xa[~mask, : base_x.shape[1]], base_x[~mask])
    assert np.allclose(xa[mask, : masking.COLUMNS], 0.0)
    assert np.allclose(xa[:, -1], mask)
    xb = masking.design(frame=frame, sites=sites, arm="B", masked=mask, fill=fill, clim=full)
    assert xb.shape[1] == base_x.shape[1] + 1 + masking.COLUMNS
    assert np.allclose(xb[~mask, : base_x.shape[1]], base_x[~mask])
    assert np.allclose(xb[~mask, base_x.shape[1] + 1 :], 0.0)
    assert (xb[mask, base_x.shape[1] + 1 :] > 0).all()
    tables = {
        y: masking.Climatology(
            mean=np.full_like(full.mean, float(y)),
            std=np.full_like(full.std, 1.0),
            widened_window_cells=0,
            pooled_half_hour_cells=0,
            cells=0,
        )
        for y in (2024, 2025, 2026)
    }
    xl = masking.design(
        frame=frame, sites=sites, arm="B", masked=mask, fill=fill, clim=None, year_clims=tables
    )
    row_year = frame["valid_time"].dt.year().to_numpy()
    assert np.allclose(xl[mask, : masking.COLUMNS], row_year[mask, None])
    # the climatology refuses a case at or after the refit
    try:
        masking.build_climatology(
            train=train, sites=sites, leave_out_year=None, refit=datetime(2025, 1, 1, tzinfo=UTC)
        )
    except AssertionError:
        pass
    else:
        msg = "a late training case was accepted"
        raise AssertionError(msg)
    # scenarios: nested share draws, cut-off masks, lead days
    leads = np.array([12.0, 23.5, 24.0, 100.0, 347.5])
    uni = np.array([0.1, 0.3, 0.6, 0.8, 0.2])
    masks = scoring.scenario_masks(lead_hours=leads, run_uniform=uni)
    assert (masks["S3_25"] <= masks["S3_50"]).all()
    assert (masks["S3_50"] <= masks["S3_75"]).all()
    assert masks["S2_24h"].tolist() == [False, False, False, True, True]
    assert masks["S1"].all()
    assert not masks["S0"].any()
    assert scoring.lead_day(lead_hours=leads).tolist() == [1, 1, 2, 5, 14]
    # pass lines
    assert scoring.p3_axis(widths=[1.0, 1.1, 1.2, 1.3, 1.5])
    assert not scoring.p3_axis(widths=[1.0, 1.1, 1.05, 1.3, 1.5])
    assert not scoring.p3_axis(widths=[1.0, 1.0, 1.0, 1.0, 1.05])
    assert scoring.p4(upper=0.005, coverage_diff=0.01, q99_diff=0.001)
    assert not scoring.p4(upper=0.02, coverage_diff=0.0, q99_diff=0.0)
    # verdict map: every branch
    yes, no = {"A": True, "B": True}, {"A": False, "B": False}
    both = {"A": True, "B": True}
    assert scoring.verdict(
        gates_ok=False, passes=yes, p2_ok=yes, p4_ok=yes, difference_a_minus_b=0.0
    ) == ("invalid", None)
    assert scoring.verdict(
        gates_ok=True, passes=both, p2_ok=yes, p4_ok=yes, difference_a_minus_b=0.04
    ) == ("supported", "A")
    assert scoring.verdict(
        gates_ok=True, passes=both, p2_ok=yes, p4_ok=yes, difference_a_minus_b=0.06
    ) == ("supported", "B")
    assert scoring.verdict(
        gates_ok=True,
        passes={"A": True, "B": False},
        p2_ok=yes,
        p4_ok=yes,
        difference_a_minus_b=9.0,
    ) == ("supported", "A")
    assert scoring.verdict(
        gates_ok=True,
        passes={"A": False, "B": True},
        p2_ok=yes,
        p4_ok=yes,
        difference_a_minus_b=-9.0,
    ) == ("supported", "B")
    assert scoring.verdict(
        gates_ok=True, passes=no, p2_ok=yes, p4_ok=yes, difference_a_minus_b=0.0
    ) == ("partly supported", None)
    assert scoring.verdict(
        gates_ok=True, passes=no, p2_ok=no, p4_ok=yes, difference_a_minus_b=0.0
    ) == ("not supported", None)
    print("selfcheck passed")


if __name__ == "__main__":
    main()
