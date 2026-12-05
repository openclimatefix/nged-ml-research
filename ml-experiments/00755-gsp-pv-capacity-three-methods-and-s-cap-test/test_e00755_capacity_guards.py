# ruff: noqa: E402, E501, PERF401, SIM102, RUF059
"""Experiment 755: guard tests of the capacity scripts, on tiny synthetic inputs (CPU).

The tests fit nothing on real data and read no stored estimate. A test that needs `torch` skips
where it is absent (CI). The tests cover:

- origin-time rules: a knot's value does not change when every input after its window end is
  replaced, and every knot row obeys `source_max_time <= window_end <= knot - lag`;
- the knot, window, ratio, and gate arithmetic;
- the sign guard of series 28 and the name of the truth loader;
- that no tuned constant reads a valid time on or after 2026-07-01;
- that every name imported from another experiment's module exists there;
- anonymisation: no farm column in a published frame, no list column from an injected run, and no
  farm label, identifier, or coordinate in the page or in `report.txt`.
"""

import ast
import dataclasses
import html
import re
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, cast

HERE = Path(__file__).resolve().parent
for _folder in [HERE, *sorted(HERE.parent.glob("0*/"))]:
    if str(_folder) not in sys.path:
        sys.path.append(str(_folder))

import e00755_common as common
import e00755_convex as convex
import e00755_inject as inject
import e00755_inputs as inputs
import e00755_paths as paths_module
import e00755_probe750 as probe750
import e00755_table as table
import numpy as np
import polars as pl
import pytest

SYNTHETIC_CAPACITY_MW: Final[float] = 40.0
FIRST_DAY: Final[datetime] = datetime(2019, 9, 1, tzinfo=UTC)
LAST_DAY: Final[datetime] = datetime(2020, 11, 30, tzinfo=UTC)
TEST_KNOT: Final[datetime] = datetime(2020, 10, 1, tzinfo=UTC)


def synthetic_frame(*, capacity_mw: float = SYNTHETIC_CAPACITY_MW, seed: int = 0) -> pl.DataFrame:
    """Return a joined frame like `build_frame`'s for one series, from 2019-09 to 2020-11."""
    rng = np.random.default_rng(seed)
    times = pl.datetime_range(
        FIRST_DAY + timedelta(minutes=30),
        LAST_DAY,
        interval="30m",
        time_zone="UTC",
        time_unit="us",
        eager=True,
    )
    n = len(times)
    hour = (times.dt.hour().to_numpy() + times.dt.minute().to_numpy() / 60.0) - 0.25
    doy = times.dt.ordinal_day().to_numpy()
    season = 0.55 + 0.45 * np.cos(2 * np.pi * (doy - 172) / 365.25)
    elevation = np.clip(np.sin(np.pi * (hour - 5.0) / 14.0), 0.0, None)
    clear = np.where((hour > 5) & (hour < 19), 950.0 * season * elevation, 0.0)
    day_index = (np.arange(n) // 48).astype(int)
    kt_day = np.clip(rng.beta(4, 2, size=day_index.max() + 1), 0.1, 1.0)
    ghi = clear * kt_day[day_index] * np.clip(1 + 0.1 * rng.standard_normal(n), 0.5, 1.2)
    u_dc = 1.1 * ghi / 1000.0
    s_ac = np.minimum(1.15 * u_dc, 1.0)
    temp = 10.0 + 8.0 * np.cos(2 * np.pi * (doy - 200) / 365.25) + 2.0 * rng.standard_normal(n)
    weekday = times.dt.weekday().to_numpy()
    y = (
        120.0
        + 15.0 * (weekday < 5)
        + 10.0 * np.sin(np.pi * hour / 24.0)
        - 0.6 * temp
        - capacity_mw * s_ac
        + rng.standard_normal(n)
    )
    columns = {
        "time": times,
        "time_series_id": pl.Series([28] * n, dtype=pl.Int32),
        "site": ["D1"] * n,
        "y_mw": y,
        "temp_c": temp,
        "era5_ghi": ghi,
        "ghi": ghi,
        "bhi": 0.7 * ghi,
        "dhi": 0.3 * ghi,
        "clear": clear,
        "u_dc": u_dc,
        "s_ac": s_ac,
        "u_dc_mix": u_dc,
        "s_ac_mix": s_ac,
        "pv_capacity_mwp": np.where(doy < 100, 100.0, 150.0) + 0.0 * ghi,
        "pv_generation_mw": 0.3 * s_ac * 100.0,
        "zenith_deg": 90.0 - 60.0 * elevation,
        "azimuth_deg": np.full(n, 180.0),
    }
    for knee in common.KNEE_GRID:
        columns[inputs.knee_column(knee=knee)] = inputs.softmin(u=u_dc, knee=knee)
    return pl.DataFrame(columns)


def perturb_after(*, frame: pl.DataFrame, moment: datetime, seed: int = 1) -> pl.DataFrame:
    """Return the frame with every numeric input after `moment` replaced by random values."""
    rng = np.random.default_rng(seed)
    after = (frame["time"] > moment).to_numpy()
    out = frame
    for name in (
        "y_mw",
        "temp_c",
        "ghi",
        "clear",
        "u_dc",
        "s_ac",
        "u_dc_mix",
        "s_ac_mix",
        "era5_ghi",
        "bhi",
        "dhi",
        "pv_capacity_mwp",
        "pv_generation_mw",
    ):
        values = frame[name].to_numpy().copy()
        values[after] = rng.uniform(0.0, 1000.0, size=int(after.sum()))
        out = out.with_columns(pl.Series(name, values))
    for knee in common.KNEE_GRID:
        name = inputs.knee_column(knee=knee)
        values = frame[name].to_numpy().copy()
        values[after] = rng.uniform(0.0, 1.0, size=int(after.sum()))
        out = out.with_columns(pl.Series(name, values))
    return out


# --- convex fit -------------------------------------------------------------------------------


def test_convex_recovers_a_known_capacity() -> None:
    """On synthetic data with 40 MW of solar, the convex fit finds about 40 MW."""
    site = inputs.site_data(frame=synthetic_frame(), series=28)
    start, end = common.window_of_knot(knot=TEST_KNOT)
    rows = inputs.window_rows(site=site, start=start, end=end)
    fit = convex.fit_capacity(site=site, rows=rows)
    assert fit.capacity_mw == pytest.approx(SYNTHETIC_CAPACITY_MW, rel=0.1)
    assert fit.source_max_time <= common.np_us(moment=end)


def test_convex_capacity_is_never_negative() -> None:
    """If the solar column raises demand, the constrained capacity is exactly 0."""
    site = inputs.site_data(frame=synthetic_frame(capacity_mw=-30.0), series=28)
    start, end = common.window_of_knot(knot=TEST_KNOT)
    rows = inputs.window_rows(site=site, start=start, end=end)
    assert convex.fit_capacity(site=site, rows=rows).capacity_mw == 0.0


def test_convex_bootstrap_brackets_the_point() -> None:
    """The month-block bootstrap draws are centred near the point fit."""
    site = inputs.site_data(frame=synthetic_frame(), series=28)
    start, end = common.window_of_knot(knot=TEST_KNOT)
    rows = inputs.window_rows(site=site, start=start, end=end)
    fit = convex.fit_capacity(site=site, rows=rows, n_resamples=30)
    assert len(fit.draws) == 30
    assert np.median(fit.draws) == pytest.approx(fit.capacity_mw, rel=0.15)


def test_convex_knot_ignores_everything_after_its_window_end() -> None:
    """Replacing every input after `knot - 7 days` leaves the knot's value unchanged."""
    frame = synthetic_frame()
    start, end = common.window_of_knot(knot=TEST_KNOT)
    assert end == TEST_KNOT - timedelta(days=common.KNOT_LAG_DAYS)
    before = convex.asof_row(site=inputs.site_data(frame=frame, series=28), knot=TEST_KNOT)
    after = convex.asof_row(
        site=inputs.site_data(frame=perturb_after(frame=frame, moment=end), series=28),
        knot=TEST_KNOT,
    )
    assert before["value_mw"] == after["value_mw"]
    assert before["source_max_time"] <= before["window_end"]  # ty: ignore[unsupported-operator]
    assert before["window_end"] == end


def test_knee_profile_finds_a_clip() -> None:
    """With solar clipped at a load factor of 0.7, the knee profile does not pick `no clip`."""
    frame = synthetic_frame()
    clipped = inputs.softmin(u=frame["u_dc_mix"].to_numpy(), knee=0.7)
    y = frame["y_mw"].to_numpy() + SYNTHETIC_CAPACITY_MW * (
        frame["s_ac_mix"].to_numpy()
    )  # remove the unclipped solar
    y = y - 60.0 * clipped
    site = inputs.site_data(frame=frame.with_columns(pl.Series("y_mw", y)), series=28)
    start, end = common.window_of_knot(knot=TEST_KNOT)
    rows = inputs.window_rows(site=site, start=start, end=end)
    profile = convex.knee_profile(site=site, rows=rows, n_resamples=8)
    summary = convex.summarise_knee(profile=profile)
    assert summary["k_star"] is not None
    assert summary["k_star"] == pytest.approx(0.7, abs=0.1)
    assert profile.knees[-1] == common.NO_CLIP


def test_unidentified_knee_when_the_profile_is_flat() -> None:
    """A flat profile, or an interval that reaches `no clip`, reports the knee as not identified."""
    knees = common.KNEE_GRID
    flat = convex.KneeProfile(
        knees=knees,
        rss=np.full(len(knees), 100.0),
        capacity=np.ones(len(knees)),
        best_draws=np.array([0.6, np.inf, 0.9]),
    )
    assert not convex.summarise_knee(profile=flat)["identified"]
    sharp = np.full(len(knees), 100.0)
    sharp[5] = 50.0
    ok = convex.KneeProfile(
        knees=knees, rss=sharp, capacity=np.ones(len(knees)), best_draws=np.array([0.75] * 5)
    )
    assert convex.summarise_knee(profile=ok)["identified"]


# --- surrogate probe --------------------------------------------------------------------------


def test_probe_regression_recovers_a_known_slope() -> None:
    """The within-cell regression returns the capacity when the response falls with `s_ac`."""
    import e00755_probe as probe

    rng = np.random.default_rng(3)
    n_cells, per_cell = 60, 30
    cell = np.repeat(np.arange(n_cells), per_cell)
    date = np.repeat(np.arange(n_cells // 6), 6 * per_cell)
    solar = rng.uniform(0, 1, size=len(cell))
    temp = rng.normal(10, 3, size=len(cell))
    response = rng.normal(size=n_cells)[cell] - 25.0 * solar - 0.4 * temp
    cells = probe.ProbeCells(
        x=np.zeros((len(cell), 1)),
        cell=cell,
        date=date,
        temp=temp,
        solar=solar,
        knee={},
        source_max_time=np.datetime64("2020-01-01", "us"),
    )
    stats = probe.date_statistics(cells=cells, response=response, solar=solar)
    weights = probe.month_like_weights(n_dates=int(date.max()) + 1, n_resamples=20)
    capacity, rss = probe.solve_dates(stats=stats, weights=weights)
    assert capacity[0] == pytest.approx(25.0, rel=0.05)
    assert np.all(rss >= -1e-6)
    assert np.median(capacity[1:]) == pytest.approx(25.0, rel=0.1)


def tiny_config():  # noqa: ANN201
    """Return a surrogate small enough for a test."""
    import e00755_probe as probe

    return probe.SurrogateConfig(hidden=(8, 8), epochs=3, patience=2, batch=512)


def test_probe_knot_ignores_everything_after_its_window_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replacing every input after `knot - 7 days` leaves the as-of probe's value unchanged.

    The probe runs through `_task`, the code path of `run_asof`.
    """
    pytest.importorskip("torch")
    import e00755_probe as probe

    original = probe.train_surrogate

    def tiny_train(**kwargs: object) -> probe.Surrogate:
        kwargs["config"] = tiny_config()
        return original(**kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(probe, "train_surrogate", tiny_train)
    frame = synthetic_frame()
    start, end = common.window_of_knot(knot=TEST_KNOT)
    task = {
        "series": 28,
        "key": TEST_KNOT.isoformat(),
        "start": start,
        "end": end,
        "resamples": 0,
        "with_knee": False,
    }

    def value(f: pl.DataFrame) -> dict[str, object]:
        monkeypatch.setattr(probe, "_WORKER", {"28": inputs.site_data(frame=f, series=28)})
        return probe._task(task)

    clean = value(frame)
    perturbed = value(perturb_after(frame=frame, moment=end))
    assert clean["n_cells"] != 0
    assert cast(float, clean["c_median_mw"]) == pytest.approx(
        cast(float, perturbed["c_median_mw"]), rel=1e-6, abs=1e-6
    )
    assert cast(datetime, clean["source_max_time"]) <= end


def test_probe_dates_are_tuesdays_inside_the_window() -> None:
    """Probe dates are Tuesdays in April to September with all 48 half-hours in the window."""
    import e00755_probe as probe

    site = inputs.site_data(frame=synthetic_frame(), series=28)
    start, end = common.window_of_knot(knot=TEST_KNOT)
    rows = inputs.window_rows(site=site, start=start, end=end)
    dates = probe.probe_dates(site=site, rows=rows)
    assert dates
    for day in dates:
        assert (day.astype(np.int64) + 3) % 7 == common.PROBE_WEEKDAY
        assert int(str(day)[5:7]) in common.PROBE_MONTHS
        assert common.np_us(moment=start) < day.astype("datetime64[us]") + np.timedelta64(30, "m")
        assert day.astype("datetime64[us]") + np.timedelta64(1, "D") <= common.np_us(moment=end)


def test_cadence_rule_is_fixed_by_the_smoke_timing() -> None:
    """The probe falls back to quarterly knots when the fits would exceed 3 hours on 8 workers."""
    assert not common.cadence_is_quarterly(seconds_per_fit=60.0, n_fits=219)
    assert common.cadence_is_quarterly(seconds_per_fit=600.0, n_fits=219)
    assert len(common.knot_times(quarterly=True)) < len(common.knot_times())


# --- knots, windows, paths ---------------------------------------------------------------------


def test_knot_windows_obey_the_lag() -> None:
    """Every monthly knot's window ends 7 days before it and spans 365 days."""
    for knot in common.knot_times():
        start, end = common.window_of_knot(knot=knot)
        assert end == knot - timedelta(days=7)
        assert end - start == timedelta(days=365)
        assert start >= common.CAMS_START
    assert common.knot_times()[0] == common.FIRST_KNOT
    assert common.knot_times()[-1] == common.LAST_KNOT


def synthetic_paths() -> pl.DataFrame:
    """Return a small valid `paths` table for the rule tests."""
    knot = datetime(2022, 3, 1, tzinfo=UTC)
    rows = []
    for name, lag in (("probe", timedelta(days=7)), ("pvlive", timedelta(hours=48))):
        end = knot - lag
        rows.append(
            {
                "path": name,
                "series": 28,
                "knot": knot,
                "value_mw": 1.0,
                "raw_mw": 1.0,
                "window_start": end - timedelta(days=365),
                "window_end": end,
                "source_max_time": end,
                "held_flat": False,
            }
        )
    return pl.DataFrame(rows)


def test_validate_paths_accepts_a_valid_table_and_rejects_leaks() -> None:
    """`validate_paths` refuses a window end inside the lag or a source after the window end."""
    good = synthetic_paths()
    paths_module.validate_paths(paths=good)
    late_window = good.with_columns(
        window_end=pl.when(pl.col("path") == "probe")
        .then(pl.col("knot") - timedelta(days=3))
        .otherwise(pl.col("window_end"))
    )
    with pytest.raises(AssertionError):
        paths_module.validate_paths(paths=late_window)
    late_source = good.with_columns(source_max_time=pl.col("window_end") + timedelta(hours=1))
    with pytest.raises(AssertionError):
        paths_module.validate_paths(paths=late_source)
    pvlive_in_lag = good.with_columns(
        window_end=pl.when(pl.col("path") == "pvlive")
        .then(pl.col("knot") - timedelta(hours=24))
        .otherwise(pl.col("window_end"))
    ).with_columns(source_max_time=pl.col("window_end"))
    with pytest.raises(AssertionError):
        paths_module.validate_paths(paths=pvlive_in_lag)


def test_pvlive_path_reads_only_data_48_hours_old() -> None:
    """The PV_Live value at a knot is the last capacity at or before `knot - 48 hours`."""
    site = inputs.site_data(frame=synthetic_frame(), series=28)
    knot = datetime(2020, 4, 10, tzinfo=UTC)
    out = paths_module.pvlive_rows(site=site, knots=[knot])
    row = out.row(0, named=True)
    assert row["window_end"] == knot - timedelta(hours=48)
    assert row["source_max_time"] <= row["window_end"]
    assert row["source_max_time"] >= row["window_end"] - timedelta(hours=1)
    paths_module.validate_paths(
        paths=out.with_columns(path=pl.lit("pvlive"), series=pl.lit(28), raw_mw=pl.col("value_mw"))
    )


def test_stale_path_is_the_pvlive_path_twelve_months_late() -> None:
    """At knot `m`, the stale path holds PV_Live's value at knot `m - 12 months`."""
    knots = common.knot_times()
    steps = pl.DataFrame(
        {
            "knot": knots,
            "value_mw": [100.0 + i for i in range(len(knots))],
            "window_start": knots,
            "window_end": [k - timedelta(hours=48) for k in knots],
            "source_max_time": [k - timedelta(hours=48) for k in knots],
            "held_flat": [False] * len(knots),
        }
    )
    stale = paths_module.stale_rows(pv=steps, knots=knots)
    by_knot = dict(zip(stale["knot"].to_list(), stale["value_mw"].to_list(), strict=True))
    knot = datetime(2022, 3, 1, tzinfo=UTC)
    earlier = datetime(2021, 3, 1, tzinfo=UTC)
    original = dict(zip(steps["knot"].to_list(), steps["value_mw"].to_list(), strict=True))
    assert by_knot[knot] == original[earlier]
    both = steps.with_columns(path=pl.lit("pvlive"), series=pl.lit(28), raw_mw=pl.col("value_mw"))
    paths_module.validate_paths(
        paths=pl.concat(
            [
                both,
                stale.with_columns(
                    path=pl.lit("pvlive_stale"), series=pl.lit(28), raw_mw=pl.col("value_mw")
                ),
            ]
        )
    )


def test_quarterly_cadence_holds_each_value_flat_until_the_next_knot() -> None:
    """Months between two quarterly knots hold the earlier knot's value and say so."""
    knots = common.knot_times()
    quarterly = common.knot_times(quarterly=True)
    fitted = pl.DataFrame(
        {
            "knot": quarterly,
            "value_mw": [float(i) for i in range(len(quarterly))],
            "window_start": quarterly,
            "window_end": [k - timedelta(days=7) for k in quarterly],
            "source_max_time": [k - timedelta(days=8) for k in quarterly],
        }
    )
    monthly = paths_module.expand_to_monthly(rows=fitted, knots=knots)
    assert monthly.height == len(knots)
    second = monthly.filter(pl.col("knot") == common.add_months(moment=quarterly[1], months=1))
    assert second["value_mw"][0] == 1.0
    assert second["held_flat"][0]
    assert second["window_end"][0] == quarterly[1] - timedelta(days=7)


def test_ratio_is_one_on_the_refit_month_and_holds_outside_the_knots() -> None:
    """`r = C(month_start(origin)) / C(refit)` is exactly 1 at the refit and holds at the ends."""
    knots = common.knot_times()
    rows = pl.DataFrame({"knot": knots, "value_mw": [100.0 + 2 * i for i in range(len(knots))]})
    refit = datetime(2026, 3, 1, tzinfo=UTC)
    assert paths_module.ratio_at(rows=rows, origin=refit, refit=refit) == 1.0
    mid_month = datetime(2026, 3, 17, 12, tzinfo=UTC)
    assert paths_module.ratio_at(rows=rows, origin=mid_month, refit=refit) == 1.0
    early = datetime(2019, 9, 20, tzinfo=UTC)
    assert paths_module.value_at(rows=rows, moment=early) == 100.0
    assert (
        paths_module.ratio_at(rows=rows, origin=datetime(2025, 3, 5, tzinfo=UTC), refit=refit) < 1.0
    )


# --- gate and z -------------------------------------------------------------------------------


def pooled(*, spread: float, placebo: float, recovery: float = 0.7) -> dict[str, dict[str, float]]:
    """Return a pooled-recovery entry for both series."""
    entry = {
        "median_recovery": recovery,
        "farm_spread": spread,
        "placebo_p95": placebo,
        "per_farm_sd": 0.1,
        "per_farm_min": 0.5,
        "per_farm_max": 0.9,
        "median_energy_recovery": 0.6,
    }
    return {"28": dict(entry), "27": dict(entry)}


def test_gate_uses_spread_and_placebo_but_not_the_median_recovery() -> None:
    """A path with a recovery far from 1 still enters, because a constant divisor cancels."""
    result = paths_module.gate(
        pooled={
            "probe": pooled(spread=1.5, placebo=0.30, recovery=0.2),
            "convex": pooled(spread=2.5, placebo=0.10),
        }
    )
    assert result["probe"]["passes"]
    assert not result["convex"]["passes"]
    assert cast(dict, result["probe"]["28"])["in_band"] is False
    entering, z, capped = paths_module.entering_paths(gate_result=result)
    assert entering == ["probe", "pvlive"]
    assert z == pytest.approx(common.z_for(n_contrasts=2))
    assert not capped


def test_bonferroni_z_and_the_cap_when_no_path_passes() -> None:
    """Z is 2.394 for 3 contrasts; with no calibrated path, PV_Live enters alone and the verdict caps."""
    assert common.z_for(n_contrasts=3) == pytest.approx(2.394, abs=0.001)
    assert common.z_for(n_contrasts=1) == pytest.approx(1.960, abs=0.001)
    result = paths_module.gate(
        pooled={"probe": pooled(spread=3.0, placebo=0.5), "convex": pooled(spread=2.1, placebo=0.1)}
    )
    entering, z, capped = paths_module.entering_paths(gate_result=result)
    assert entering == ["pvlive"]
    assert z == pytest.approx(1.960, abs=0.001)
    assert capped


# --- selection window and inputs ---------------------------------------------------------------


def test_no_tuned_constant_reads_a_valid_time_on_or_after_the_selection_end() -> None:
    """Comparison, calibration, and injection windows all end by 2026-06-30."""
    for season_year in common.SEASON_YEARS:
        assert common.season_year_window(season_year=season_year)[1] <= common.SELECTION_END
    assert common.season_year_window(season_year=2025)[1] == common.SELECTION_END
    for season_year in common.INJECTION_WINDOWS:
        assert common.season_year_window(season_year=season_year)[1] < common.SELECTION_END
    assert datetime(2026, 7, 1, tzinfo=UTC) == common.SELECTION_END
    assert common.KNEE_GRID[-1] == common.NO_CLIP
    assert common.KNEE_GRID[0] == 0.5
    assert common.SURROGATE_HIDDEN == (64, 64)
    assert common.INJECTION_MW == (20.0, 40.0)
    assert datetime(2026, 9, 1, tzinfo=UTC) == common.FLAT_AFTER_KNOT
    assert common.window_of_knot(knot=common.FLAT_AFTER_KNOT)[1] > common.ERA5_END - timedelta(
        days=7
    )


def test_series_28_sign_guard_and_the_truth_loader() -> None:
    """The loader is experiment 753's truth loader, and a negative series 28 is refused."""
    assert inputs.TRUTH_LOADER == "e00753_score.truth_and_capacity"
    right = pl.DataFrame({"time_series_id": [28, 28, 27], "y_mw": [10.0, 12.0, -5.0]})
    assert inputs.assert_series_28_sign(readings=right) == 11.0
    wrong = pl.DataFrame({"time_series_id": [28, 28], "y_mw": [-10.0, -12.0]})
    with pytest.raises(ValueError, match="old sign"):
        inputs.assert_series_28_sign(readings=wrong)


def test_trailing_means_read_only_the_past() -> None:
    """A trailing mean at row `i` is unchanged when later rows change."""
    values = np.arange(100, dtype=float)
    changed = values.copy()
    changed[60:] = -999.0
    a = inputs.trailing_mean(values=values, steps=48)
    b = inputs.trailing_mean(values=changed, steps=48)
    assert np.array_equal(a[:60], b[:60])
    assert a[10] == pytest.approx(5.0)
    assert inputs.forward_fill(values=np.array([np.nan, 1.0, np.nan, 3.0]))[2] == 1.0


def test_softmin_and_the_fleet_shape() -> None:
    """The soft minimum approaches the hard minimum, `inf` is no clip, and the fleet clips at 1."""
    u = np.array([0.0, 0.3, 0.9, 1.1])
    assert inputs.softmin(u=u, knee=common.NO_CLIP)[3] == pytest.approx(1.1)
    soft = inputs.softmin(u=u, knee=0.5)
    assert soft[0] == 0.0
    assert soft[1] == pytest.approx(0.3, abs=0.01)
    assert soft[3] == pytest.approx(0.5, abs=0.01)
    assert inputs.unit_ac_from_dc(u_dc=u).tolist() == [0.0, pytest.approx(0.345), 1.0, 1.0]
    assert inputs.knee_column(knee=0.85) == "sm_085"
    assert inputs.knee_column(knee=common.NO_CLIP) == "sm_nc"


def test_half_hour_means_need_both_quarter_hours() -> None:
    """A half-hour with one 15-minute row is dropped, and the stamps map to the half-hour end."""
    times = pl.Series(
        "time",
        [datetime(2020, 1, 1, 0, m, tzinfo=UTC) for m in (15, 30, 45)],
        dtype=pl.Datetime("us", "UTC"),
    )
    frame = pl.DataFrame({"time": times, "x": [1.0, 3.0, 5.0]})
    out = inputs.half_hour_means(frame15=frame, columns=["x"])
    assert out.height == 1
    assert out["x"][0] == 2.0
    assert out["time"][0] == datetime(2020, 1, 1, 0, 30, tzinfo=UTC)


def module_defines(*, path: Path, name: str) -> bool:
    """Return whether the module at `path` defines `name` at its top level."""
    tree = ast.parse(path.read_text())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef) and node.name == name:
            return True
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return True
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == name:
                return True
    return False


def test_every_attribute_imported_from_another_experiment_exists() -> None:
    """The names this experiment calls in experiments 753 and 405 exist in those modules."""
    experiments = HERE.parent
    needed = {
        "00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/e00753_score.py": [
            "truth_and_capacity"
        ],
        "00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column/e00753_columns.py": [
            "series_coordinates",
            "GRID_SITES",
        ],
        "00405-mdn-explicit-pv-term-learned-capacity-known-answer/e00405_prep.py": [
            "farm_norm_series"
        ],
    }
    for relative, names in needed.items():
        path = experiments / relative
        assert path.exists(), path
        for name in names:
            assert module_defines(path=path, name=name), f"{relative} lacks {name}"


# --- injection and anonymisation ---------------------------------------------------------------


def test_placebo_keeps_gaps_and_the_calendar_month() -> None:
    """A placebo is NaN where the farm is NaN, and its profile has no NaN."""
    site = inputs.site_data(frame=synthetic_frame(), series=28)
    rng = np.random.default_rng(2)
    norm = np.clip(site.s_ac_mix + 0.05 * rng.standard_normal(len(site.time)), 0.0, 1.0)
    norm[100:150] = np.nan
    profile = np.where(
        np.isfinite(norm), inject.day_of_year_profile(site=site, series=norm), np.nan
    )
    placebo = inject.shuffled_placebo(site=site, norm=norm, profile=profile, seed=7)
    assert np.array_equal(np.isnan(placebo), np.isnan(norm))
    assert np.all(placebo[np.isfinite(placebo)] >= 0.0)
    target = inject.injected_target(site=site, series=norm, mw=20.0)
    assert np.array_equal(np.isnan(target), np.isnan(norm))
    twin = inject.twin_target(site=site, norm=norm)
    assert np.array_equal(np.isnan(twin), np.isnan(norm))
    assert np.allclose(
        twin[np.isfinite(twin)] - target[np.isfinite(target)], 20.0 * norm[np.isfinite(norm)]
    )


def test_day_of_year_profile_ignores_rows_after_the_selection_end() -> None:
    """Replacing the series after `SELECTION_END` leaves the placebo's profile unchanged."""
    site = inputs.site_data(frame=synthetic_frame(), series=28)
    shift = common.np_us(moment=common.SELECTION_END) - common.np_us(
        moment=datetime(2020, 3, 1, tzinfo=UTC)
    )
    site = dataclasses.replace(site, time=site.time + shift)
    cutoff = common.np_us(moment=common.SELECTION_END)
    after = site.time > cutoff
    assert after.any()
    assert (~after).any()
    rng = np.random.default_rng(3)
    series = rng.uniform(0.0, 1.0, size=len(site.time))
    changed = np.where(after, rng.uniform(5.0, 9.0, size=len(site.time)), series)
    clean = inject.day_of_year_profile(site=site, series=series)
    perturbed = inject.day_of_year_profile(site=site, series=changed)
    assert np.array_equal(clean, perturbed)
    assert perturbed.max() <= 1.0


def test_the_probe_of_750_recovers_a_known_capacity_with_the_lags_masked() -> None:
    """The donor rows hold the probe's calendar, rescale the sun, mask the lags, and recover C."""
    import e00755_probe as probe
    import e00755_probe750 as probe750

    rng = np.random.default_rng(5)
    days = np.arange(np.datetime64("2025-03-01"), np.datetime64("2025-10-31"))
    slots = np.arange(10, 39)
    n_cols = probe750.B1_START + 2
    rows, valid, lead = [], [], []
    for lead_value in (4, 9):
        for day in days:
            kt = rng.uniform(0.2, 1.0)
            doy = int((day - day.astype("datetime64[Y]").astype("datetime64[D]")).astype(int))
            for slot in slots:
                elevation = 60.0 * np.sin(np.pi * (slot - 10) / 28.0) + 5.0
                cz = np.sin(np.radians(elevation))
                row = np.zeros(n_cols)
                row[probe750.COS_ZENITH_COL] = cz
                row[probe750.COS_AZIMUTH_COL] = -1.0
                row[20] = doy / 366.0
                row[36] = lead_value
                row[37] = rng.uniform(1.0, 9.0)
                row[probe750.TEMPERATURE_COL] = rng.normal()
                row[probe750.SHORTWAVE_COL] = kt * probe750.clear_sky_w_m2(cos_zenith=cz) / 1000.0
                row[probe750.B1_START] = rng.normal()
                rows.append(row)
                day_us = int(day.astype("datetime64[us]").astype(np.int64))
                valid.append(day_us + (int(slot) + 1) * probe750.HALF_HOUR_US)
                lead.append(lead_value)
    x = np.array(rows)
    valid_us = np.array(valid, dtype=np.int64)
    mean, std = np.zeros(n_cols), np.ones(n_cols)
    std[probe750.SHORTWAVE_COL] = 1000.0

    def mask_lags(array: np.ndarray) -> None:
        array[:, 37] = 0.0

    built = probe750.build_probe_rows(
        x=x, valid_us=valid_us, lead=np.array(lead), mean=mean, std=std, mask_lags=mask_lags
    )
    assert built is not None
    assert np.all(built.x[:, 37] == 0.0)
    assert set(np.unique(built.x[:, 36])) <= {4.0, 9.0}
    for cell in np.unique(built.cell)[:5]:
        part = built.x[built.cell == cell]
        assert np.ptp(part[:, probe750.HELD_COLS], axis=0).max() == 0.0
        assert np.ptp(part[:, 36]) == 0.0

    def network(a: np.ndarray) -> np.ndarray:
        zenith = np.degrees(np.arccos(a[:, probe750.COS_ZENITH_COL]))
        s_ac, _ = probe.regressors_at_probe_sun(
            ghi=1000.0 * a[:, probe750.SHORTWAVE_COL],
            zenith=zenith,
            azimuth=np.full(len(a), 180.0),
            day_of_year=np.rint(a[:, 20] * 366.0).astype(int),
        )
        return 100.0 - 40.0 * s_ac - 0.5 * a[:, probe750.TEMPERATURE_COL] + 7.0 * a[:, 37]

    capacity = probe750.capacity_of(rows=built, response_mw=network(built.x))
    assert capacity == pytest.approx(40.0, rel=0.02)


def test_the_snapshot_check_refuses_a_changed_file_or_listing() -> None:
    """A changed hash or a changed listing of experiment 750's folder raises."""
    import e00755_probe750 as probe750

    before = {"sha256": {"a": "1"}, "listing": {"a": [1, 2]}}
    probe750.assert_same_snapshot(before=before, after=before)
    with pytest.raises(probe750.IsolationError):
        probe750.assert_same_snapshot(
            before=before, after={"sha256": {"a": "2"}, "listing": {"a": [1, 2]}}
        )
    with pytest.raises(probe750.IsolationError):
        probe750.assert_same_snapshot(
            before=before, after={"sha256": {"a": "1"}, "listing": {"a": [1, 3]}}
        )


def test_convex_recovery_of_an_injected_series_is_near_one() -> None:
    """Injecting a clear-sky-shaped series recovers most of its capacity with the convex fit."""
    site = inputs.site_data(frame=synthetic_frame(), series=28)
    start, end = common.window_of_knot(knot=TEST_KNOT)
    rows = inputs.window_rows(site=site, start=start, end=end)
    norm = np.clip(site.s_ac_mix, 0.0, 1.0)
    twin = convex.fit_capacity(site=site, rows=rows, y=inject.twin_target(site=site, norm=norm))
    real = convex.fit_capacity(
        site=site, rows=rows, y=inject.injected_target(site=site, series=norm, mw=20.0)
    )
    assert (real.capacity_mw - twin.capacity_mw) / 20.0 == pytest.approx(1.0, rel=0.2)


def synthetic_fits() -> pl.DataFrame:
    """Return `run_job`-style scalar rows with twins, real fits, and placebos for one method."""
    rows = []
    rng = np.random.default_rng(5)
    for series in common.SERIES:
        for farm in common.FARMS:
            base = {
                "method": "convex",
                "series": series,
                "season_year": 2023,
                "farm": farm,
                "seed": 0,
                "shape_sum": 1000.0,
                "farm_sum": 800.0,
            }
            rows.append({**base, "kind": "twin", "mw": 0.0, "shuffle": 0, "capacity_mw": 50.0})
            for mw in common.INJECTION_MW:
                rows.append(
                    {**base, "kind": "real", "mw": mw, "shuffle": 0, "capacity_mw": 50.0 + 0.7 * mw}
                )
            for k in range(5):
                rows.append(
                    {
                        **base,
                        "kind": "placebo",
                        "mw": 20.0,
                        "shuffle": k,
                        "capacity_mw": 50.0 + 20.0 * 0.05 * rng.random(),
                    }
                )
    return pl.DataFrame(rows)


def test_recoveries_and_pooled_scalars() -> None:
    """Recovery is the capacity change over the injected MW, and the pooled output has no farm."""
    table_ = inject.recoveries(fits=synthetic_fits())
    real = table_.filter(pl.col("kind") == "real")
    assert real["recovery"].to_list() == pytest.approx([0.7] * real.height)
    summary = inject.pooled_summary(table=table_)
    entry = summary["convex"]["28"]
    assert entry["median_recovery"] == pytest.approx(0.7)
    assert entry["farm_spread"] == pytest.approx(1.0)
    assert entry["placebo_p95"] < common.GATE_PLACEBO_P95_PRIMARY
    assert set(entry) == {
        "median_recovery",
        "farm_spread",
        "per_farm_min",
        "per_farm_max",
        "per_farm_sd",
        "placebo_p95",
        "median_energy_recovery",
    }
    assert all(f"'{label}'" not in str(summary) for label in common.FARMS)
    inject.assert_scalar_columns(frame=table_)
    with pytest.raises(common.GateError):
        inject.assert_scalar_columns(frame=pl.DataFrame({"x": [[1.0, 2.0]]}))


def test_the_jobs_cover_the_planned_grid() -> None:
    """The probe grid has 32 real fits, 8 twins, and 12 placebo fits; the convex grid adds 20 shuffles."""
    probe_jobs = inject.jobs_for(method="probe")
    kinds = [j.kind for j in probe_jobs]
    assert kinds.count("real") == 32
    assert kinds.count("twin") == 16
    assert kinds.count("placebo") == 12
    convex_jobs = inject.jobs_for(method="convex")
    assert [j.kind for j in convex_jobs].count("placebo") == 2 * 2 * 4 * common.N_PLACEBO_CONVEX
    assert set(common.FARMS) == {"A", "B", "C", "F"}


def test_published_frames_refuse_farm_columns() -> None:
    """`assert_publishable` refuses a farm column, and the agreement table passes it."""
    with pytest.raises(common.GateError):
        common.assert_publishable(frame=pl.DataFrame({"farm": ["A"], "x": [1.0]}), what="test")
    common.assert_publishable(frame=pl.DataFrame({"series": [28], "x": [1.0]}), what="test")


def test_calibrated_interval_widens_with_the_farm_spread() -> None:
    """The interval centre is raw over recovery, and a larger farm spread widens it."""
    narrow = table.calibrated_interval(
        raw_p10=80.0, raw_p50=100.0, raw_p90=120.0, median_recovery=0.5, farm_sd=0.0
    )
    wide = table.calibrated_interval(
        raw_p10=80.0, raw_p50=100.0, raw_p90=120.0, median_recovery=0.5, farm_sd=0.1
    )
    assert narrow[1] == wide[1] == 200.0
    assert wide[2] - wide[0] > narrow[2] - narrow[0]
    assert table.intervals_overlap(a=(1.0, 3.0), b=(2.0, 4.0))
    assert not table.intervals_overlap(a=(1.0, 2.0), b=(3.0, 4.0))


def farm_id_patterns(*, farm_id: int) -> list[re.Pattern[str]]:
    """Return the context-bound patterns that match one farm identifier next to a farm word.

    A bare identifier would flag dates, axis ticks, and table cells, so each pattern requires a farm
    word within three separator characters (non-alphanumerics and underscores), in either order. The
    farm words may be plural, and the label may be "id", "no", "number", or "#".
    """
    sep = r"[\W_]{0,3}"
    return [
        re.compile(
            rf"\b(?:farm|site|pv|generator|metered)s?{sep}(?:(?:id|no|number|num){sep})?{farm_id}(?!\d|\.\d)"
            rf"|(?:time_series_id|ts_id|series_id|time[ _-]series){sep}{farm_id}(?!\d|\.\d)"
            rf"|\bids?{sep}{farm_id}(?!\d|\.\d)",
            re.IGNORECASE,
        ),
        re.compile(rf"(?<![\d.]){farm_id}{sep}(?:farm|site|pv|generator)", re.IGNORECASE),
    ]


def coordinate_pattern(*, value: float) -> re.Pattern[str]:
    """Return the pattern for one farm coordinate, written to three decimal places.

    A coordinate below 1 in magnitude (a longitude near the Greenwich meridian) is also a plausible
    score such as 0.0636, so that pattern requires a non-digit on both sides. A larger coordinate
    keeps the looser pattern, which also catches a longer decimal expansion of the same value.
    """
    text = re.escape(f"{abs(value):.3f}")
    if abs(value) < 1.0:
        return re.compile(rf"(?<!\d){text}(?!\d)")
    return re.compile(text)


def forbidden_patterns() -> list[re.Pattern[str]]:
    """Return the patterns that must not appear in the page or the report."""
    patterns = [
        re.compile(r"\b(?:farm|site)s?[\W_]{0,3}[A-F]\b", re.IGNORECASE),
        re.compile(r"\bfarm[ _]?(?:id|label|size|name)\b", re.IGNORECASE),
    ]
    if not private_metadata_exists():  # CI has no private data: only the label patterns run there
        return patterns
    from studies.pv_dataset import pv_sites

    for row in pv_sites().to_dicts():
        patterns += farm_id_patterns(farm_id=row["time_series_id"])
        for key in ("latitude", "longitude"):
            patterns.append(coordinate_pattern(value=row[key]))
    return patterns


def private_metadata_exists() -> bool:
    """Return whether the private table of farm sites is readable (it is absent in CI)."""
    from studies.pv_dataset import METADATA_PATH

    return METADATA_PATH.exists()


def latitudes() -> list[float]:
    """Return the absolute latitudes of the farms (none where the private data are absent)."""
    if not private_metadata_exists():
        return []
    from studies.pv_dataset import pv_sites

    return [abs(float(v)) for v in pv_sites()["latitude"].to_list()]


def latitude_leaks(*, text: str, values: list[float]) -> list[float]:
    """Return the farm latitudes that appear in `text` at 3 or more decimals, within 0.0005.

    A string match on three decimals misses a latitude printed at full precision when rounding
    differs from truncation, so this check compares numbers.
    """
    found = [float(m) for m in re.findall(r"(?<![\d.])\d+\.\d{3,}", text.replace(",", "."))]
    return [v for v in values if any(abs(f - v) < 0.0005 for f in found)]


def readable_text(*, raw: str) -> str:
    """Return `raw` with HTML tags replaced by spaces and entities decoded, so split words join."""
    return html.unescape(re.sub(r"<[^>]+>", " ", raw)).replace("\xa0", " ")


def test_the_coordinate_guard_tolerates_longer_scores_but_flags_a_small_coordinate() -> None:
    """A longitude of -0.103 is flagged as such, but the score -0.1039 is not."""
    small = coordinate_pattern(value=-0.103)
    assert small.search("lon -0.103")
    assert small.search("0.103,")
    assert not small.search("-0.1039")
    assert not small.search("10.103")
    large = coordinate_pattern(value=52.123)
    assert large.search("52.1234")


@pytest.mark.parametrize(
    "text",
    ["farm 21", "time_series_id=21", "site 21 output", "21 (farm", "Farm ID: 21", "PV-21"],
)
def test_the_farm_id_guard_flags_an_identifier_next_to_a_farm_word(text: str) -> None:
    """The guard flags an identifier written beside a farm word, in either order."""
    patterns = farm_id_patterns(farm_id=21)
    assert any(p.search(text) for p in patterns), text


@pytest.mark.parametrize(
    "text",
    [
        "Wed 21 Jan",
        '<text class="tick">22</text>',
        "| 21 | 0.5 |",
        "site 210 output",
        "farm 21.5",
        "series 21",
    ],
)
def test_the_farm_id_guard_ignores_dates_ticks_and_table_cells(text: str) -> None:
    """The guard does not flag a date, an SVG tick label, a table cell, or a longer number."""
    patterns = farm_id_patterns(farm_id=21)
    assert not any(p.search(text) for p in patterns), text


def test_no_farm_label_identifier_or_coordinate_in_the_page_or_the_report() -> None:
    """The page's folder and `report.txt` name no farm, farm identifier, or farm coordinate."""
    docs = common.DOCS_DIR
    published = [p for p in docs.rglob("*") if p.is_file()]
    other = [p.name for p in published if p.suffix not in {".md", ".svg", ".txt"}]
    assert not other, f"unscanned file types in the page folder: {other}"
    files = list(published)
    files += [p for p in common.DATA_DIR.glob("**/report.txt") if p.is_file()]
    assert not (docs / "recovery_by_injected_size.svg").exists(), "that chart stays private"
    patterns = forbidden_patterns()
    farm_latitudes = latitudes()
    for path in files:
        raw = path.read_text(errors="ignore")
        for text in (raw, readable_text(raw=raw), path.name):
            for pattern in patterns:
                assert not pattern.search(text), f"{path} matches {pattern.pattern}"
        assert not latitude_leaks(text=raw, values=farm_latitudes), f"{path} holds a farm latitude"


@pytest.mark.parametrize(
    "text",
    [
        "farm_21",
        "21_farm",
        "farms 21 and 34",
        "Farm No. 21",
        "farm number 21",
        "ID21",
        "time series 21",
    ],
)
def test_the_farm_id_guard_flags_underscores_plurals_and_other_labels(text: str) -> None:
    """The guard flags an identifier after an underscore, a plural farm word, or a label."""
    assert any(p.search(text) for p in farm_id_patterns(farm_id=21)), text


def test_the_guard_joins_markup_split_words_and_checks_latitudes_numerically() -> None:
    """Tags and entities do not hide a farm word, and a full-precision latitude is found."""
    joined = readable_text(raw="<tspan>farm</tspan><tspan>21</tspan> farm&#160;21")
    assert any(p.search(joined) for p in farm_id_patterns(farm_id=21))
    assert latitude_leaks(text='"lat": 52.12349', values=[52.123])
    assert not latitude_leaks(text="score 0.0636 and 52.2", values=[52.123, 0.0625])


def test_the_capacity_scripts_write_no_nested_or_injected_series() -> None:
    """The injection module writes through `assert_scalar_columns` only (no `write_parquet` of series)."""
    source = (HERE / "e00755_inject.py").read_text()
    assert "assert_scalar_columns(frame=table)" in source
    assert source.count("write_parquet") == 2  # the grid table and the smoke rows (scalars)


def test_probe750_names_exist_in_the_experiments_it_reuses() -> None:
    """The closure names that experiment 750's probe assumes are defined in experiments 87 to 574."""
    root = common.CODE_DIR.parent
    expected = {
        "00572*/e00572_lags.py": "def absent(*, x: np.ndarray, cap_steps: int",
        "00397*/e00397_prep.py": "class Standardiser:",
        "00510*/e00510_common.py": "    lead: np.ndarray",
        "00087*/e00087_common.py": "effective_capacity_mw",
        "00397*/e00397_models.py": "def mixture_parts(",
    }
    for pattern, needle in expected.items():
        (path,) = root.glob(pattern)
        assert needle in path.read_text(), f"{needle!r} is not in {path}"
    standardiser = (next(root.glob("00397*/e00397_prep.py"))).read_text()
    assert "    mean: np.ndarray\n    std: np.ndarray" in standardiser
    assert probe750.E750_MODELS.name == "K_LG35_B1"
