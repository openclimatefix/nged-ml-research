# ruff: noqa: DTZ001, E402 - the tables hold naive UTC times; sys.path is set first
"""Tests of experiment 802's settings, gate, PV_Live inputs, look-ahead audit, and scoring rules.

The tests build small synthetic frames and read no data file. Tests that need `torch` skip where
it is missing, as in CI.
"""

import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00802_paths import add_to_sys_path

add_to_sys_path()

import e00802_gate
import e00802_inputs
import e00802_score
from e00799_settings import NATIONAL_SERIES_ID, Job
from e00802_gate import GateError, chain_finished, code_fingerprint, require_markers, script_hashes
from e00802_inputs import (
    add_pv_live,
    audit_oracle_rows,
    placebo_donors,
    pv_live_hourly,
)
from e00802_lookahead import lag_leak_count, placebo_report, reference_problems
from e00802_settings import (
    ARMS_802,
    CONTRAST_LEVEL,
    NESO_SOLAR_COLUMNS,
    PV_COLUMNS,
    REFUTED_ABOVE_MW,
    SETTINGS_802,
    STAGES,
    SUPPORTED_BELOW_MW,
    plan_jobs,
)

FIRST_HOUR = datetime(2025, 6, 10, 0)
SERIES = (NATIONAL_SERIES_ID, "_A", "_B")


def half_hours(*, area: str, start: datetime, hours: int, level: float) -> pl.DataFrame:
    """Return a download-shaped frame of `hours` hours of half-hours with a constant output."""
    times = [start + timedelta(minutes=30 * index) for index in range(2 * hours)]
    return pl.DataFrame(
        {
            "time": times,
            "pes_id": [0] * len(times),
            "area": [area] * len(times),
            "generation_mw": [level + index for index in range(len(times))],
            "installed_capacity_mwp": [100.0] * len(times),
            "capacity_mwp": [100.0] * len(times),
            "updated_at": times,
        }
    ).with_columns(pl.col("time").dt.replace_time_zone("UTC"))


def pv_download(*, path: Path, hours: int = 24 * 40) -> Path:
    """Write a synthetic download for the national area and two groups."""
    frames = [
        half_hours(area=area, start=FIRST_HOUR, hours=hours, level=level)
        for area, level in (("GB", 10.0), ("_A", 1.0), ("_B", 2.0))
    ]
    pl.concat(frames).write_parquet(path)
    return path


def rows_frame(*, days: int = 30) -> pl.DataFrame:
    """Return a rows table of each series and hour of `days` days, with the audit's columns."""
    times = [FIRST_HOUR + timedelta(hours=hour) for hour in range(24 * days)]
    return pl.DataFrame(
        [
            {
                "series_id": series,
                "time": time,
                "local_date": time.date(),
                "measured_cutoff": time - timedelta(hours=30),
                "day_lag_end": time - timedelta(hours=40),
                "week_lag_end": time - timedelta(hours=190),
                "other": float(index),
            }
            for series in SERIES
            for index, time in enumerate(times)
        ]
    ).sort("series_id", "time")


@pytest.fixture
def pv_table(tmp_path: Path) -> pl.DataFrame:
    """Return the hourly table of a synthetic download."""
    return pv_live_hourly(path=pv_download(path=tmp_path / "pv.parquet"))


def test_plan_has_the_planned_chain_counts_and_every_seed() -> None:
    """Plan has the planned chain counts and every seed."""
    first = plan_jobs(settings=SETTINGS_802, phase="A")
    second = plan_jobs(settings=SETTINGS_802, phase="B")
    assert (len(first), len(second)) == (STAGES[0].chains, STAGES[1].chains) == (36, 222)
    assert {job.seed for job in first + second} == {0, 1, 2}
    assert {job.arm for job in first} == {"k1-o", "k1-ns", "k1-op"}
    assert {job.arm for job in second} == {"k1-o", "k1-ns"}
    months = {job.month for job in first} | {job.month for job in second}
    assert len(months) == 41
    assert not {job.month for job in first} & {job.month for job in second}
    assert first[0] == Job(phase="A", arm="k1-o", month="2025-01", seed=0)


def test_plan_refuses_a_stage_it_does_not_have() -> None:
    """Plan refuses a stage it does not have."""
    with pytest.raises(ValueError, match="no stage"):
        plan_jobs(settings=SETTINGS_802, phase="E")


def test_the_arms_add_exactly_the_planned_columns() -> None:
    """The arms add exactly the planned columns."""
    by_name = {arm.name: arm for arm in ARMS_802}
    assert by_name["k1-o"].add_weather == PV_COLUMNS == by_name["k1-op"].add_weather
    assert by_name["k1-ns"].add_weather == NESO_SOLAR_COLUMNS
    assert all(arm.origin == "09utc" and not arm.drop for arm in ARMS_802)
    assert CONTRAST_LEVEL == 98.33


def test_stage_estimates_stay_under_the_stop_lines() -> None:
    """Stage estimates stay under the stop lines."""
    assert sum(stage.estimate_gpu_hours for stage in STAGES) < SETTINGS_802.stop_line_gpu_hours
    assert sum(stage.stop_line_gpu_hours for stage in STAGES) <= SETTINGS_802.stop_line_gpu_hours
    for stage in STAGES:
        assert stage.chains * stage.estimate_gpu_hours_per_chain == pytest.approx(
            stage.estimate_gpu_hours, abs=0.2
        )


def test_script_hashes_cover_this_folder_only() -> None:
    """Script hashes cover this folder only, in the format of `gate_record`."""
    hashes = script_hashes()
    assert "e00802_gate.py" in hashes
    assert not any("/" in name or name.startswith("e00799") for name in hashes)
    assert code_fingerprint() == code_fingerprint()


def test_reused_files_are_pinned(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Every experiment 799 file matches its main-branch hash, and a changed file is refused."""
    e00802_gate.require_pinned_reused_files()
    monkeypatch.setattr(e00802_gate, "REUSED_DIR", tmp_path)
    with pytest.raises(GateError, match=r"e00799_world\.py"):
        e00802_gate.require_pinned_reused_files()


def test_markers_gate_the_phase(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Markers gate the phase."""
    monkeypatch.setattr(e00802_gate, "experiment_dir", lambda: tmp_path)
    with pytest.raises(GateError, match="is missing"):
        require_markers()
    (tmp_path / "review").mkdir()
    body = json.dumps({"scripts": script_hashes()})
    for marker in e00802_gate.MARKERS:
        (tmp_path / "review" / f"{marker}.json").write_text(body)
    require_markers()
    stale = {**script_hashes(), "e00802_gate.py": "0" * 64}
    (tmp_path / "review" / "smoke_review.json").write_text(json.dumps({"scripts": stale}))
    with pytest.raises(GateError, match=r"e00802_gate\.py"):
        require_markers()


def test_smoke_folder_must_lie_under_the_scratch_folder(tmp_path: Path) -> None:
    """Smoke folder must lie under the scratch folder."""
    with pytest.raises(ValueError, match="not under"):
        e00802_gate.output_root(smoke=True, smoke_dir=tmp_path)


def test_a_chain_finished_under_other_code_is_unfinished(tmp_path: Path) -> None:
    """A chain finished under other code is unfinished."""
    (tmp_path / "done.json").write_text(json.dumps({"fingerprint": "old"}))
    assert not chain_finished(folder=tmp_path)
    (tmp_path / "done.json").write_text(json.dumps({"fingerprint": code_fingerprint()}))
    assert chain_finished(folder=tmp_path)


def test_hourly_pv_live_is_the_mean_of_two_half_hours(pv_table: pl.DataFrame) -> None:
    """Hourly pv live is the mean of two half hours."""
    national = pv_table.filter(pl.col("series_id") == NATIONAL_SERIES_ID).sort("time")
    first = national.row(0, named=True)
    assert first["time"] == FIRST_HOUR
    assert first["pv_live_generation_mw"] == pytest.approx((10.0 + 11.0) / 2)
    assert first["pv_live_load_factor"] == pytest.approx(first["pv_live_generation_mw"] / 100.0)
    assert set(pv_table["series_id"]) == set(SERIES)
    assert pv_table["time"].dtype == pl.Datetime("us")


def test_an_hour_with_one_half_hour_is_left_out(tmp_path: Path) -> None:
    """An hour with one half hour is left out."""
    frame = half_hours(area="GB", start=FIRST_HOUR, hours=3, level=1.0)
    path = tmp_path / "gap.parquet"
    frame.filter(pl.col("time") != pl.col("time").min() + timedelta(minutes=30)).write_parquet(path)
    hours = pv_live_hourly(path=path)["time"].to_list()
    assert FIRST_HOUR not in hours
    assert len(hours) == 2


def test_the_join_keeps_the_rows_and_adds_only_the_two_columns(pv_table: pl.DataFrame) -> None:
    """The join keeps the rows and adds only the two columns."""
    rows = rows_frame()
    oracle = add_pv_live(rows=rows, pv=pv_table)
    assert oracle.height == rows.height
    assert oracle.drop(*PV_COLUMNS).equals(rows)
    row = oracle.filter((pl.col("series_id") == "_A") & (pl.col("time") == FIRST_HOUR)).row(
        0, named=True
    )
    assert row["pv_live_generation_mw"] == pytest.approx(1.5)


def test_a_missing_pv_live_value_is_refused(pv_table: pl.DataFrame) -> None:
    """A missing pv live value is refused."""
    rows = rows_frame(days=45)
    with pytest.raises(ValueError, match="missing"):
        add_pv_live(rows=rows, pv=pv_table)


def test_a_rows_table_that_already_holds_the_columns_is_refused(pv_table: pl.DataFrame) -> None:
    """A rows table that already holds the columns is refused."""
    rows = rows_frame().with_columns(pv_live_generation_mw=pl.lit(0.0))
    with pytest.raises(ValueError, match="already hold"):
        add_pv_live(rows=rows, pv=pv_table)


YEARS = (2023, 2024, 2025)


def multi_year_pv(*, path: Path) -> pl.DataFrame:
    """Return the hourly table of 20 June days in each of three years, with distinct levels."""
    frames = [
        half_hours(
            area=area,
            start=datetime(year, 6, 1) + timedelta(days=day),
            hours=24,
            level=level + 1000.0 * (year - 2023) + 37.0 * day,
        )
        for area, level in (("GB", 10.0), ("_A", 1.0), ("_B", 2.0))
        for year in YEARS
        for day in range(20)
    ]
    pl.concat(frames).write_parquet(path)
    return pv_live_hourly(path=path)


def multi_year_rows() -> pl.DataFrame:
    """Return rows of each series for 20 June days in three years, with lag times."""
    times = [
        datetime(year, 6, 1) + timedelta(hours=hour) for year in YEARS for hour in range(24 * 20)
    ]
    return pl.DataFrame(
        [
            {
                "series_id": series,
                "time": time,
                "local_date": time.date(),
                "day_lag_time": time - timedelta(days=1),
                "week_lag_time": time - timedelta(days=7),
            }
            for series in SERIES
            for time in times
        ]
    ).sort("series_id", "time")


def test_placebo_donors_come_from_another_year_of_the_same_month() -> None:
    """Placebo donors come from another year of the same month, on the same day of the month."""
    dates = [date(year, month, day) for year in YEARS for month in (2, 6) for day in range(1, 29)]
    donors = placebo_donors(dates=dates, seed=802)
    assert all(donor.year != day.year for day, donor in donors.items())
    assert all((donor.month, donor.day) == (day.month, day.day) for day, donor in donors.items())
    assert placebo_donors(dates=dates, seed=802) == donors
    assert placebo_donors(dates=dates, seed=1) != donors
    leap = placebo_donors(dates=[date(2024, 2, 29), date(2025, 2, 28), date(2023, 2, 1)], seed=3)
    assert leap[date(2024, 2, 29)] in {date(2025, 2, 28), date(2023, 2, 28)}


def test_a_donor_outside_the_covered_range_is_skipped_to_another_year() -> None:
    """A donor outside the covered range is skipped to the next year, never the date's own."""
    dates = [date(year, 10, 1) for year in (2020, 2021, 2022, 2023)]
    donors = placebo_donors(dates=dates, seed=5, donor_range=(date(2020, 10, 2), date(2023, 12, 1)))
    assert all(donor.year not in {day.year, 2020} for day, donor in donors.items())
    assert donors[date(2020, 10, 1)] != date(2020, 10, 1)


def test_a_month_that_occurs_in_one_year_has_no_donor() -> None:
    """A month that occurs in one year has no donor and is refused."""
    with pytest.raises(ValueError, match="no donor"):
        placebo_donors(dates=[date(2025, 6, 1)], seed=1)


def test_the_placebo_gives_every_series_the_same_donor_date(tmp_path: Path) -> None:
    """The placebo gives every series the same donor date and leaks nothing through a lag."""
    pv = multi_year_pv(path=tmp_path / "pv.parquet")
    rows = multi_year_rows()
    oracle = add_pv_live(rows=rows, pv=pv)
    placebo = add_pv_live(rows=rows, pv=pv, placebo_seed=802)
    donors = placebo_donors(dates=rows["local_date"].unique().to_list(), seed=802)
    for series in SERIES:
        for time in (datetime(2024, 6, 12, 5), datetime(2025, 6, 18, 17)):
            donor = donors[time.date()]
            borrowed = datetime.combine(donor, time.time())
            got = placebo.filter((pl.col("series_id") == series) & (pl.col("time") == time))
            want = oracle.filter((pl.col("series_id") == series) & (pl.col("time") == borrowed))
            assert got["pv_live_generation_mw"].item() == want["pv_live_generation_mw"].item()
    assert placebo.drop(*PV_COLUMNS).equals(rows)
    report = placebo_report(oracle=oracle, placebo=placebo)
    assert report["violations"] == []
    assert report["lag_slot_leaks"] == {"day_lag_time": 0, "week_lag_time": 0}


def test_the_lag_leak_check_catches_a_within_month_shift_by_the_lag() -> None:
    """The lag leak check counts rows when a placebo shifts every date by exactly the lag."""
    rows = multi_year_rows().with_columns(pv_live_generation_mw=pl.lit(5.0))
    dates = rows["local_date"].unique().to_list()
    leaking = {day: day + timedelta(days=1) for day in dates}
    counts = lag_leak_count(oracle=rows, donors=leaking)
    assert counts["day_lag_time"] > 0
    assert counts["week_lag_time"] == 0
    safe = placebo_donors(dates=dates, seed=802)
    assert lag_leak_count(oracle=rows, donors=safe) == {"day_lag_time": 0, "week_lag_time": 0}


def test_the_audit_passes_clean_oracle_rows_and_names_the_post_origin_columns(
    pv_table: pl.DataFrame,
) -> None:
    """The audit passes clean oracle rows and names the post origin columns."""
    rows = rows_frame()
    report = audit_oracle_rows(original=rows, oracle=add_pv_live(rows=rows, pv=pv_table))
    assert report["violations"] == []
    assert report["post_origin_columns"] == list(PV_COLUMNS)


def test_the_audit_catches_a_changed_column_a_new_column_and_a_late_lag(
    pv_table: pl.DataFrame,
) -> None:
    """The audit catches a changed column a new column and a late lag."""
    rows = rows_frame()
    oracle = add_pv_live(rows=rows, pv=pv_table)
    changed = oracle.with_columns(other=pl.col("other") + 1.0)
    assert "differ" in " ".join(audit_oracle_rows(original=rows, oracle=changed)["violations"])
    extra = oracle.with_columns(extra=pl.lit(1.0))
    assert "added" in " ".join(audit_oracle_rows(original=rows, oracle=extra)["violations"])
    late = oracle.with_columns(day_lag_end=pl.col("measured_cutoff") + timedelta(hours=1))
    original_late = rows.with_columns(day_lag_end=pl.col("measured_cutoff") + timedelta(hours=1))
    messages = audit_oracle_rows(original=original_late, oracle=late)["violations"]
    assert "after the measured cutoff" in " ".join(messages)


def test_reference_reports_must_exist_and_be_clean(tmp_path: Path) -> None:
    """Reference reports must exist and be clean."""
    assert len(reference_problems(root=tmp_path)) == 2
    (tmp_path / "lookahead").mkdir()
    (tmp_path / "lookahead" / "09utc.json").write_text(json.dumps({"violations": {}}))
    (tmp_path / "lookahead" / "training_targets.json").write_text(json.dumps({"violation": "x"}))
    problems = reference_problems(root=tmp_path)
    assert len(problems) == 1
    assert "training_targets" in problems[0]


def bounds(*, lower: float, upper: float, estimate: float) -> dict[str, float]:
    """Return a contrast's numbers with the same bootstrap and t bounds."""
    return {
        "estimate": estimate,
        "bootstrap_lower": lower,
        "bootstrap_upper": upper,
        "t_lower": lower,
        "t_upper": upper,
    }


def test_the_verdict_lines_are_fixed_in_mw() -> None:
    """The verdict lines are fixed in mw."""
    assert (SUPPORTED_BELOW_MW, REFUTED_ABOVE_MW) == (-51.0, -20.0)
    verdict = e00802_score.verdict
    assert verdict(c1=bounds(lower=-90.0, upper=-60.0, estimate=-75.0)) == "supported"
    assert verdict(c1=bounds(lower=-15.0, upper=10.0, estimate=-2.0)) == "refuted"
    assert verdict(c1=bounds(lower=-80.0, upper=-5.0, estimate=-40.0)) == "partly supported"
    assert verdict(c1=bounds(lower=-80.0, upper=0.0, estimate=-60.0)) == "inconclusive"
    assert verdict(c1=bounds(lower=-60.0, upper=-45.0, estimate=-52.0)) == "inconclusive"


def test_the_verdict_needs_the_bootstrap_and_the_t_interval_to_agree() -> None:
    """The verdict needs the bootstrap and the t interval to agree."""
    c1 = bounds(lower=-90.0, upper=-60.0, estimate=-75.0) | {"t_upper": -40.0}
    assert e00802_score.verdict(c1=c1) != "supported"


def test_share_of_the_gap_scales_the_interval_by_the_planned_gap() -> None:
    """Share of the gap scales the interval by the planned gap."""
    share = e00802_score.share_of_gap(
        c1=bounds(lower=-80.0, upper=-20.0, estimate=-51.0), measured_gap_mw=100.0
    )
    assert share["share_of_plan_gap"] == pytest.approx(0.5)
    assert share["share_of_plan_gap_lower"] == pytest.approx(20.0 / 102.0)
    assert share["share_of_plan_gap_upper"] == pytest.approx(80.0 / 102.0)
    assert share["share_of_measured_gap"] == pytest.approx(0.51)


def loss_frame(*, daylight_error: dict[str, float], night_error: float = 100.0) -> pl.DataFrame:
    """Return per-row losses of K1, `K1-O`, and the placebo for two months."""
    rows = [
        {
            "system": system,
            "month": month,
            "utc_hour": utc_hour,
            "ae": error if 8 <= utc_hour <= 17 else night_error,
        }
        for system, error in daylight_error.items()
        for month in ("2025-04", "2025-07")
        for utc_hour in range(24)
    ]
    return pl.DataFrame(rows)


def test_the_positive_control_needs_a_daylight_gain_in_april_and_july() -> None:
    """The positive control needs a daylight gain in april and july."""
    losses = loss_frame(daylight_error={"k1": 900.0, "k1-o": 600.0})
    result = e00802_score.positive_control(losses=losses, months=["2025-04", "2025-07"])
    assert result["passes"]
    flat = loss_frame(daylight_error={"k1": 900.0, "k1-o": 900.0})
    assert not e00802_score.positive_control(losses=flat, months=["2025-04", "2025-07"])["passes"]
    worse_in_july = losses.with_columns(
        ae=pl.when((pl.col("system") == "k1-o") & (pl.col("month") == "2025-07"))
        .then(pl.col("ae") + 1000.0)
        .otherwise(pl.col("ae"))
    )
    result = e00802_score.positive_control(losses=worse_in_july, months=["2025-04", "2025-07"])
    assert not result["passes"]


def test_the_sunniest_tenth_is_chosen_within_each_month(monkeypatch: pytest.MonkeyPatch) -> None:
    """The sunniest tenth is chosen within each month."""
    days = [date(2025, 1, 1) + timedelta(days=index) for index in range(60)]
    frame = pl.concat(
        [
            pl.DataFrame(
                {
                    "series_id": [NATIONAL_SERIES_ID] * 24,
                    "time": [
                        datetime.combine(day, datetime.min.time()) + timedelta(hours=hour)
                        for hour in range(24)
                    ],
                    "pv_live_generation_mw": [10.0 * (index + 1) / 24] * 24,
                    "pv_live_load_factor": [0.0] * 24,
                }
            )
            for index, day in enumerate(days)
        ]
    )
    monkeypatch.setattr(e00802_score, "pv_live_hourly", lambda: frame)
    sunny = sorted(e00802_score.sunny_days().filter(pl.col("sunny_day"))["local_date"].to_list())
    january = [day for day in sunny if day.month == 1]
    february = [day for day in sunny if day.month == 2]
    assert january == [date(2025, 1, d) for d in range(28, 32)]
    assert february[-1] == date(2025, 2, 28)
    assert 3 <= len(february) <= 4


def test_the_slice_table_adds_the_daylight_and_sunny_day_slices() -> None:
    """The slice table adds the daylight and sunny day slices."""
    assert set(e00802_score.extra_masks()) == {"daylight_hours", "sunniest_tenth_of_days"}


def test_imports_of_experiment_799_attributes_exist() -> None:
    """Imports of experiment 799 attributes exist."""
    pytest.importorskip("torch")
    import e00802_chain
    import e00802_launch

    assert e00802_chain.PLACEBO_ARM == "k1-op"
    assert e00802_launch.LAUNCH_PHASES == ("A", "B", "smoke")


def test_the_launcher_refuses_a_stage_without_its_report_and_screen(tmp_path: Path) -> None:
    """The launcher refuses a stage without its report and screen."""
    pytest.importorskip("torch")
    import e00802_launch

    assert "pv_live" in str(e00802_launch.refuse_phase(root=tmp_path, phase="A"))
    (tmp_path / "lookahead").mkdir()
    report = tmp_path / "lookahead" / "pv_live.json"
    report.write_text(json.dumps({"violations": [], "code_fingerprint": "0" * 64}))
    assert "other code" in str(e00802_launch.refuse_phase(root=tmp_path, phase="A"))
    report.write_text(
        json.dumps({"violations": [], "code_fingerprint": e00802_launch.code_fingerprint()})
    )
    assert e00802_launch.refuse_phase(root=tmp_path, phase="A") is None
    assert "screen.json" in str(e00802_launch.refuse_phase(root=tmp_path, phase="B"))
    (tmp_path / "scores").mkdir()
    screen = tmp_path / "scores" / "screen.json"
    screen.write_text(json.dumps({"advance": True}))
    assert "other code" in str(e00802_launch.refuse_phase(root=tmp_path, phase="B"))
    fingerprint = e00802_launch.code_fingerprint()
    screen.write_text(json.dumps({"advance": False, "code_fingerprint": fingerprint}))
    assert "does not advance" in str(e00802_launch.refuse_phase(root=tmp_path, phase="B"))
    screen.write_text(json.dumps({"advance": True, "code_fingerprint": fingerprint}))
    assert e00802_launch.refuse_phase(root=tmp_path, phase="B") is None
    assert e00802_launch.refuse_phase(root=tmp_path, phase="smoke", smoke=True) is None
    jobs = e00802_launch.phase_jobs(settings=SETTINGS_802, phase="smoke")
    assert [job.arm for job in jobs] == ["k1-o", "k1-ns", "k1-op"]


def test_the_oracle_module_exposes_what_the_chain_imports() -> None:
    """The oracle module exposes what the chain imports."""
    for name in ("add_pv_live", "pv_live_hourly", "placebo_donors", "audit_oracle_rows"):
        assert hasattr(e00802_inputs, name)
