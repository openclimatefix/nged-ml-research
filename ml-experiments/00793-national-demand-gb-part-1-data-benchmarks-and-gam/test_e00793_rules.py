"""Tests of experiment 793's look-ahead rules, input readers, and population weights.

Every test builds a small synthetic frame, so no test needs the private data folder.
"""

# ruff: noqa: D103, ANN001, ANN201, DTZ001 - names document tests; every time here is naive UTC
import ast
import importlib
import json
import os
import signal
import sys
import threading
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Never

import h3
import numpy as np
import polars as pl
import pytest
import shapely
import xarray as xr

HERE = Path(__file__).resolve().parent
FRANCE_DIR = HERE.parent / "00778-national-demand-france-part-1-data-benchmarks-and-gam"
MARKET_DIR = HERE.parents[1] / "studies" / "market_downloads"
for folder in (HERE, FRANCE_DIR, MARKET_DIR):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

settings = pytest.importorskip("e00793_settings")
sources = pytest.importorskip("e00793_sources")
dynamical = pytest.importorskip("e00793_dynamical")
lookahead = pytest.importorskip("e00793_lookahead")
population = pytest.importorskip("e00793_population")
gam = pytest.importorskip("e00793_gam")

GB_793 = settings.GB_793


# ---------------------------------------------------------------------------------------------
# Every imported attribute exists
# ---------------------------------------------------------------------------------------------


def test_every_imported_attribute_exists():
    checked = 0
    for path in sorted(HERE.glob("e00793_*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                try:
                    module = importlib.import_module(node.module)
                except ModuleNotFoundError:
                    pytest.fail(f"{path.name}: module {node.module} does not import")
                for alias in node.names:
                    assert hasattr(module, alias.name), f"{path.name}: {node.module}.{alias.name}"
                    checked += 1
    assert checked > 50


# ---------------------------------------------------------------------------------------------
# AGV: signs and vintages
# ---------------------------------------------------------------------------------------------


def _agv_rows(rows: list[tuple]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={
            "gsp_group": pl.String,
            "time": pl.Datetime("us"),
            "settlement_run": pl.String,
            "cdca_run_number": pl.Int16,
            "import_export": pl.String,
            "take_mwh": pl.Float64,
            "settlement_date": pl.Date,
            "flow_run_date": pl.Date,
        },
        orient="row",
    )


T0 = datetime(2025, 1, 10, 12)
D0 = date(2025, 1, 10)


def test_signed_agv_nets_import_minus_export():
    raw = _agv_rows(
        [
            ("_A", T0, "SF", 1, "I", 1000.0, D0, date(2025, 1, 28)),
            ("_A", T0, "SF", 1, "E", 50.0, D0, date(2025, 1, 28)),
            ("_P", T0, "SF", 1, "I", 10.0, D0, date(2025, 1, 28)),
            ("_P", T0, "SF", 1, "E", 400.0, D0, date(2025, 1, 28)),
        ]
    )
    signed = sources.signed_agv(raw=raw).sort("gsp_group")
    assert signed["net_mwh"].to_list() == [950.0, -390.0]
    assert signed["net_mw"].to_list() == [1900.0, -780.0]


def test_signed_agv_refuses_negative_take_and_unknown_indicator():
    base = ("_A", T0, "SF", 1, "I", 1.0, D0, date(2025, 1, 28))
    with pytest.raises(ValueError, match="negative"):
        sources.signed_agv(raw=_agv_rows([(*base[:5], -1.0, *base[6:])]))
    with pytest.raises(ValueError, match="indicator"):
        sources.signed_agv(raw=_agv_rows([(*base[:4], "X", *base[5:])]))


def _vintage_frame() -> pl.DataFrame:
    raw = _agv_rows(
        [
            ("_A", T0, "II", 1, "I", 100.0, D0, date(2025, 1, 15)),
            ("_A", T0, "SF", 1, "I", 110.0, D0, date(2025, 2, 5)),
            ("_A", T0, "SF", 2, "I", 111.0, D0, date(2025, 2, 5)),
            ("_A", T0, "R1", 1, "I", 120.0, D0, date(2025, 3, 20)),
        ]
    )
    return sources.signed_agv(raw=raw).with_columns(
        published_at=(pl.col("flow_run_date") + pl.duration(days=2)).cast(pl.Datetime("us"))
    )


@pytest.mark.parametrize(
    ("decision", "run", "value"),
    [
        (datetime(2025, 1, 16, 23), None, None),
        (datetime(2025, 1, 17), "II", 200.0),
        (datetime(2025, 2, 6, 23), "II", 200.0),
        (datetime(2025, 2, 7), "SF", 222.0),
        (datetime(2025, 3, 22), "R1", 240.0),
    ],
)
def test_agv_vintage_reads_only_runs_published_by_the_decision(decision, run, value):
    chosen = sources.agv_vintage(agv=_vintage_frame(), decision_time=decision)
    if run is None:
        assert chosen.is_empty()
    else:
        assert chosen["settlement_run"].item() == run
        assert chosen["net_mw"].item() == value


# ---------------------------------------------------------------------------------------------
# ENS run availability
# ---------------------------------------------------------------------------------------------


def _availability() -> pl.DataFrame:
    runs = [datetime(2026, 1, day) for day in (10, 11, 13, 14)]
    commits = pl.DataFrame(
        {
            "init_time": [datetime(2026, 1, 9), *runs],
            "committed_at": [
                datetime(2026, 1, 9, 8),
                datetime(2026, 1, 10, 8, 30),
                datetime(2026, 1, 11, 10, 45),
                datetime(2026, 1, 13, 8, 50),
                datetime(2026, 1, 14, 9, 0),
            ],
        }
    )
    return dynamical.availability(runs=runs, commits=commits, delay_hours=9)


def _chosen(target_day: date, origin_name: str) -> tuple[datetime | None, datetime | None]:
    origin = GB_793.origin(name=origin_name)
    when = datetime.combine(target_day - timedelta(days=1), datetime.min.time()) + timedelta(
        hours=origin.hour_utc
    )
    permitted = dynamical.permitted_run(origin_time=when, origin=origin)
    return dynamical.available_run(available=_availability(), permitted=permitted, origin_time=when)


def test_run_committed_on_time_is_read():
    run, available_at = _chosen(date(2026, 1, 11), "09utc")
    assert run == datetime(2026, 1, 10)
    assert available_at == datetime(2026, 1, 10, 8, 30)


def test_late_run_falls_back_to_the_previous_run():
    run, _ = _chosen(date(2026, 1, 12), "09utc")
    assert run == datetime(2026, 1, 10)
    run_noon, _ = _chosen(date(2026, 1, 12), "12utc")
    assert run_noon == datetime(2026, 1, 11)


def test_missing_run_falls_back_to_the_previous_run():
    run, _ = _chosen(date(2026, 1, 13), "09utc")
    assert run == datetime(2026, 1, 11)


def test_commit_exactly_at_the_origin_is_readable():
    run, _ = _chosen(date(2026, 1, 15), "09utc")
    assert run == datetime(2026, 1, 14)


def test_eight_o_clock_origin_reads_the_run_two_days_before():
    run, _ = _chosen(date(2026, 1, 15), "08utc")
    assert run == datetime(2026, 1, 13)


def test_run_older_than_the_history_uses_init_plus_delay():
    table = _availability()
    first = table.filter(pl.col("init_time") == datetime(2026, 1, 10))
    assert first["source"].item() == "dynamical_history"
    old = dynamical.availability(
        runs=[datetime(2025, 6, 1)],
        commits=table.head(0).rename({"available_at": "committed_at"}).drop("source"),
        delay_hours=9,
    )
    assert old["available_at"].item() == datetime(2025, 6, 1, 9)
    assert old["source"].item() == "init_plus_delay"


def test_every_run_expanded_before_one_completion_gets_that_completion():
    base = [datetime(2026, 10, day) for day in range(1, 31)]
    events = [
        ("Expand dataset", datetime(2026, 11, 1, 8, 5), [*base, datetime(2026, 11, 1)]),
        ("Update worker 3", datetime(2026, 11, 1, 8, 15), None),
        ("Update at 2026-11-01", datetime(2026, 11, 1, 8, 25), None),
        ("Expand dataset", datetime(2026, 11, 2, 8, 5), [*base, datetime(2026, 11, 1)]),
        ("Update at 2026-11-02", datetime(2026, 11, 2, 8, 25), None),
    ]
    inits = [*base, datetime(2026, 11, 1)]
    for day in range(3, 17):
        inits = [*inits, datetime(2026, 11, day)]
        events.append(("Expand dataset", datetime(2026, 11, day, 8, 5), list(inits)))
        events.append(("Update worker 1", datetime(2026, 11, day, 8, 10), None))
    events.append(("Update at 2026-11-17", datetime(2026, 11, 17, 8, 30), None))
    backfill = [datetime(2026, 9, day) for day in range(1, 11)]
    events.append(("Expand dataset", datetime(2026, 11, 18, 8, 5), [*backfill, *inits]))
    events.append(("Update at 2026-11-18", datetime(2026, 11, 18, 8, 30), None))
    # After an outage, one expansion adds several new runs at once.
    catch_up = [datetime(2026, 11, day) for day in range(17, 21)]
    events.append(("Expand dataset", datetime(2026, 11, 20, 13, 0), [*backfill, *inits, *catch_up]))
    events.append(("Update at 2026-11-20", datetime(2026, 11, 20, 15, 8), None))
    commits = dynamical.commit_times_from_history(events=events)
    by_run = dict(commits.iter_rows())
    assert by_run[datetime(2026, 11, 1)] == datetime(2026, 11, 1, 8, 25)
    for day in range(3, 17):
        assert by_run[datetime(2026, 11, day)] == datetime(2026, 11, 17, 8, 30)
    for day in range(17, 21):
        assert by_run[datetime(2026, 11, day)] == datetime(2026, 11, 20, 15, 8)
    # The runs in the store before the walk, and a backfill behind the newest run, get none.
    assert datetime(2026, 10, 15) not in by_run
    assert datetime(2026, 9, 5) not in by_run
    assert commits.height == 19


def test_the_transfer_counts_the_inner_chunks_the_box_touches():
    touched = dynamical.touched_chunks(
        init_index=2249,
        lat=slice(114, 163),
        lon=slice(685, 730),
        chunks=(1, 85, 51, 32, 32),
        shards=(1, 85, 51, 320, 320),
    )
    # Latitude rows 3 to 5 and longitude columns 21 to 22 of 32-cell chunks: one shard holds
    # rows 0 to 9, and columns 20 to 29 lie in the third shard.
    assert touched == {(2249, 0, 0, 0, 2): [31, 32, 41, 42, 51, 52]}


def test_the_transfer_ledger_survives_a_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(dynamical, "TRANSFER_LEDGER", tmp_path / "transfer.json")
    assert dynamical.read_ledger() == 0
    dynamical.write_ledger(transferred=28_000_000, runs=1)
    assert dynamical.read_ledger() == 28_000_000
    dynamical.write_ledger(transferred=56_000_000, runs=2)
    assert dynamical.read_ledger() == 56_000_000
    assert not (tmp_path / "transfer.json.partial").exists()


# ---------------------------------------------------------------------------------------------
# NESO issues and capacity
# ---------------------------------------------------------------------------------------------


def _ndf_issue(*, publish: datetime, first: datetime, last: datetime, mw: float) -> pl.DataFrame:
    times = pl.datetime_range(first, last, interval="30m", eager=True).alias("time")
    return pl.DataFrame({"time": times}).with_columns(
        publish_time=pl.lit(publish), demand_mw=pl.lit(mw)
    )


@pytest.mark.parametrize(
    ("target", "offset_hours"), [(date(2026, 1, 11), 0), (date(2026, 7, 11), 1)]
)
def test_ndf_as_of_combines_issues_to_cover_the_whole_local_day(target, offset_hours):
    """The 08:45 local issue covers 05:00 D to 05:00 D+1; a rolling issue covers 00:00 to 05:00."""
    day_before = datetime.combine(target - timedelta(days=1), datetime.min.time())
    local_midnight = datetime.combine(target, datetime.min.time()) - timedelta(hours=offset_hours)
    main = _ndf_issue(
        publish=day_before + timedelta(hours=8.75 - offset_hours),
        first=local_midnight + timedelta(hours=5),
        last=local_midnight + timedelta(hours=28, minutes=30),
        mw=1.0,
    )
    rolling = _ndf_issue(
        publish=day_before + timedelta(hours=8, minutes=15 - 60 * offset_hours),
        first=day_before + timedelta(hours=9),
        last=local_midnight + timedelta(hours=4, minutes=30),
        mw=2.0,
    )
    late = _ndf_issue(
        publish=day_before + timedelta(hours=9, minutes=30),
        first=day_before + timedelta(hours=10),
        last=local_midnight + timedelta(hours=28, minutes=30),
        mw=9.0,
    )
    ndf = pl.concat([main, rolling, late]).select("publish_time", "time", "demand_mw")
    decisions = pl.DataFrame(
        {"local_date": [target], "decision_time": [day_before + timedelta(hours=9)]}
    )
    chosen = sources.ndf_as_of(ndf=ndf, decision_times=decisions)
    assert chosen.height == 48
    assert (chosen["local_date"] == target).all()
    assert chosen["time"].min() == local_midnight
    assert (
        chosen.filter(pl.col("time") < local_midnight + timedelta(hours=5))["demand_mw"].to_list()
        == [2.0] * 10
    )
    assert (
        chosen.filter(pl.col("time") >= local_midnight + timedelta(hours=5))["demand_mw"] == 1.0
    ).all()
    assert (chosen["publish_time"] <= day_before + timedelta(hours=9)).all()


def test_ndf_as_of_takes_a_rolling_issue_published_between_08_45_and_09_00_utc():
    target = date(2026, 1, 11)
    day_before = datetime(2026, 1, 10)
    main = _ndf_issue(
        publish=day_before + timedelta(hours=8, minutes=45),
        first=datetime(2026, 1, 11, 5),
        last=datetime(2026, 1, 12, 4, 30),
        mw=1.0,
    )
    rolling = _ndf_issue(
        publish=day_before + timedelta(hours=8, minutes=55),
        first=day_before + timedelta(hours=9),
        last=datetime(2026, 1, 11, 6, 30),
        mw=2.0,
    )
    ndf = pl.concat([main, rolling]).select("publish_time", "time", "demand_mw")
    decisions = pl.DataFrame(
        {"local_date": [target], "decision_time": [day_before + timedelta(hours=9)]}
    )
    chosen = sources.ndf_as_of(ndf=ndf, decision_times=decisions)
    assert chosen.height == 48
    # The newer rolling issue wins every half-hour it covers, including 05:00 to 06:30.
    assert chosen.filter(pl.col("time") <= datetime(2026, 1, 11, 6, 30))[
        "demand_mw"
    ].unique().to_list() == [2.0]
    assert chosen.filter(pl.col("time") > datetime(2026, 1, 11, 6, 30))[
        "demand_mw"
    ].unique().to_list() == [1.0]


def _embedded_archive(path: Path, *, issue_clock: str) -> Path:
    """Write two embedded issues at 12:12, one in January and one in July 2025.

    `issue_clock` is `local` (NESO's convention: July's first half-hour ends at 11:30 UTC) or `utc`
    (a changed convention: July's first half-hour would end at 12:30 UTC).
    """
    july_end = "11:30:00" if issue_clock == "local" else "12:30:00"
    pl.DataFrame(
        {
            "Forecast_Datetime": ["2025-01-10T12:12:00"] * 2 + ["2025-07-10T12:12:13"] * 2,
            "DATE_GMT": ["2025-01-10T00:00:00"] * 2 + ["2025-07-10T00:00:00"] * 2,
            "TIME_GMT": ["12:30:00", "13:00:00", july_end, "13:30:00"],
            "EMBEDDED_SOLAR_CAPACITY": ["17000", "17000", "18000", "18000"],
        }
    ).write_parquet(path)
    return path


def test_embedded_issue_times_are_read_as_local_time_and_converted_to_utc(tmp_path):
    issues = sources.read_embedded_capacity(
        path=_embedded_archive(tmp_path / "embedded.parquet", issue_clock="local")
    )
    assert issues["issue_time"].to_list() == [
        datetime(2025, 1, 10, 12, 12),
        datetime(2025, 7, 10, 11, 12, 13),
    ]
    assert issues["embedded_solar_capacity_mw"].to_list() == [17000.0, 18000.0]


def test_embedded_clock_check_refuses_issue_times_that_are_not_local(tmp_path):
    with pytest.raises(ValueError, match="London local time"):
        sources.read_embedded_capacity(
            path=_embedded_archive(tmp_path / "embedded.parquet", issue_clock="utc")
        )


def _changed_archive(path: Path) -> Path:
    """Write the two 2025 issues, a January 2026 issue, and two issues in NESO's changed format.

    The January 2026 issue follows the old convention. The July and November 2026 issues follow the
    archive's convention from mid-June 2026: issued at 12:54 local time, with the first half-hour
    ending 95 minutes later in July (read as London local time) and 30 minutes later in November.
    Without the cut-off, 2026's summer and winter gaps differ by 77 minutes and the clock check
    fails.
    """
    _embedded_archive(path, issue_clock="local")
    old = pl.read_parquet(path)
    changed = pl.DataFrame(
        {
            "Forecast_Datetime": [
                "2026-01-10T12:12:00",
                "2026-07-10T12:54:30",
                "2026-11-10T12:54:30",
            ],
            "DATE_GMT": ["2026-01-10T00:00:00", "2026-07-10T00:00:00", "2026-11-10T00:00:00"],
            "TIME_GMT": ["12:30:00", "13:30:00", "13:30:00"],
            "EMBEDDED_SOLAR_CAPACITY": ["21000", "22000", "23000"],
        }
    )
    pl.concat([old, changed]).write_parquet(path)
    return path


def test_embedded_clock_check_ignores_issues_from_the_archive_change(tmp_path):
    issues = sources.read_embedded_capacity(path=_changed_archive(tmp_path / "embedded.parquet"))
    assert issues.height == 5
    pre = issues.filter(pl.col("issue_time") < sources.ARCHIVE_CHANGE_FROM)
    assert pre["issue_time"].to_list() == [
        datetime(2025, 1, 10, 12, 12),
        datetime(2025, 7, 10, 11, 12, 13),
        datetime(2026, 1, 10, 12, 12),
    ]


def test_an_issue_from_the_archive_change_reads_the_later_of_its_two_times(tmp_path):
    issues = sources.read_embedded_capacity(path=_changed_archive(tmp_path / "embedded.parquet"))
    post = issues.filter(pl.col("issue_time") >= sources.ARCHIVE_CHANGE_FROM)
    # July: 12:54:30 as UTC is an hour later than 12:54:30 BST (11:54:30 UTC); November: equal.
    assert post["issue_time"].to_list() == [
        datetime(2026, 7, 10, 12, 54, 30),
        datetime(2026, 11, 10, 12, 54, 30),
    ]
    assert post["embedded_solar_capacity_mw"].to_list() == [22000.0, 23000.0]


def test_the_archive_change_cut_off_is_the_start_of_the_sealed_block():
    assert sources.ARCHIVE_CHANGE_FROM.strftime("%Y-%m") == settings.GB.sealed_from_month


def test_capacity_reads_the_newest_issue_and_the_declared_exception_before_the_archive():
    issues = pl.DataFrame(
        {
            "issue_time": [datetime(2019, 1, 1, 8), datetime(2019, 1, 2, 10)],
            "embedded_solar_capacity_mw": [13000.0, 13100.0],
        }
    )
    historic = pl.DataFrame(
        {
            "time": [datetime(2018, 12, 31, 12), datetime(2019, 1, 2, 12)],
            "embedded_solar_capacity_mw": [12900.0, 13050.0],
        }
    )
    decisions = pl.DataFrame(
        {
            "local_date": [date(2018, 12, 31), date(2019, 1, 2), date(2019, 1, 3)],
            "decision_time": [
                datetime(2018, 12, 30, 9),
                datetime(2019, 1, 1, 9),
                datetime(2019, 1, 2, 9),
            ],
        }
    )
    chosen = sources.capacity_as_of(issues=issues, historic=historic, decision_times=decisions)
    assert chosen["solar_capacity_mw"].to_list() == [12900.0, 13000.0, 13000.0]
    assert chosen["capacity_from_archive"].to_list() == [False, True, True]


# ---------------------------------------------------------------------------------------------
# Hours, calendar, and lags
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("day", "hours"), [(date(2025, 3, 30), 23), (date(2025, 10, 26), 25)])
def test_clock_change_days_hold_23_and_25_hours(day, hours):
    start = datetime(2025, 3, 29) if day.month == 3 else datetime(2025, 10, 25)
    half_hours = pl.DataFrame(
        {"time": pl.datetime_range(start, start + timedelta(days=3), "30m", eager=True)}
    ).with_columns(value=pl.lit(1.0), time=pl.col("time").cast(pl.Datetime("us")))
    hourly = sources.hourly_mean(frame=half_hours, value="value")
    days = hourly.with_columns(local_date=sources.local_date_of(time=pl.col("time")))
    assert days.filter(pl.col("local_date") == day).height == hours


def test_bank_holiday_rules_match_known_days():
    holidays = sources.bank_holidays_by_rule(years=range(2020, 2024))
    for day in (date(2020, 5, 8), date(2022, 6, 3), date(2022, 9, 19), date(2023, 5, 8)):
        assert day in holidays
    assert date(2020, 5, 4) not in holidays
    assert date(2021, 12, 27) in holidays
    assert date(2021, 12, 28) in holidays
    assert len([day for day in holidays if day.year == 2023]) == 9


def test_bank_holiday_file_disagreement_raises(tmp_path):
    path = tmp_path / "bank_holidays.json"
    path.write_text(json.dumps({"england-and-wales": {"events": [{"date": "2023-01-02"}]}}))
    with pytest.raises(ValueError, match="disagree"):
        sources.bank_holidays(path=path, nation="england-and-wales")


def test_day_lag_needs_both_half_hours_published_by_the_origin():
    times = [datetime(2026, 1, 10, hour) for hour in range(4, 9)]
    national = pl.DataFrame(
        {
            "time": times,
            "local_date": [date(2026, 1, 10)] * 5 + [],
            "target": [1.0, 2.0, 3.0, 4.0, 5.0],
            "target_publish_time": [t + timedelta(hours=1) for t in times[:3]]
            + [datetime(2026, 1, 10, 9, 5), datetime(2026, 1, 10, 9, 30)],
        }
    ).vstack(
        pl.DataFrame(
            {
                "time": [datetime(2026, 1, 11, 4)],
                "local_date": [date(2026, 1, 11)],
                "target": [9.0],
                "target_publish_time": [datetime(2026, 1, 11, 5)],
            }
        )
    )
    lags = gam.cutoff_lags(origin=GB_793.origin(name="09utc"), national=national)
    row = lags.filter(pl.col("local_date") == date(2026, 1, 11))
    assert row["load1d"].item() == 3.0
    assert row["load1d_end"].item() == datetime(2026, 1, 10, 7)
    assert row["load1d_fallback"].item()


# ---------------------------------------------------------------------------------------------
# Look-ahead rules
# ---------------------------------------------------------------------------------------------


def _gam_row() -> dict:
    return {
        "local_date": date(2025, 4, 15),
        "origin": "09utc",
        "fold_first_day": date(2025, 4, 1),
        "load1d_end": datetime(2025, 4, 14, 8),
        "load1d_publish_time": datetime(2025, 4, 14, 8, 0),
        "load1w_end": datetime(2025, 4, 8, 13),
        "ens_init_time": datetime(2025, 4, 14),
        "ens_available_at": datetime(2025, 4, 14, 8, 40),
        # Local midnight of 7 April 2025 (British Summer Time) is 23:00 UTC on 6 April.
        "correction_window_end": datetime(2025, 4, 6, 23),
        "path_era5_end": None,
        "train_era5_end": datetime(2025, 3, 25),
        "train_target_end": datetime(2025, 3, 28, 23),
        "train_features_end": datetime(2025, 3, 28, 23),
        "states_used": 4000,
        "filter_features_end": datetime(2025, 4, 13, 23),
        "filter_row_end": datetime(2025, 4, 13, 23),
        "smoother_start_end": datetime(2025, 4, 12, 23),
        "capacity_from_archive": True,
        "capacity_issue_time": datetime(2025, 4, 14, 8, 30),
        "forecast_weather_missing": 0,
    }


GAM_BREAKS = {
    "load1d ends by the cutoff": {"load1d_end": datetime(2025, 4, 14, 9)},
    "load1d was published by the origin": {"load1d_publish_time": datetime(2025, 4, 14, 9, 1)},
    "the ENS run is at or before the permitted run": {"ens_init_time": datetime(2025, 4, 15)},
    "the ENS run was committed by the origin": {"ens_available_at": datetime(2025, 4, 14, 9, 1)},
    "the ENS correction reads ERA5 at least 8 days before the target day": {
        "correction_window_end": datetime(2025, 4, 7)
    },
    "the forecast path reads ERA5 at least 7 days before the fold": {
        "path_era5_end": datetime(2025, 3, 26)
    },
    "training rows read ERA5 at least 7 days before the fold": {
        "train_era5_end": datetime(2025, 3, 25, 1)
    },
    "training targets end by the fold's target cutoff": {
        "train_target_end": datetime(2025, 3, 29, 1)
    },
    "the filter state holds only rows known by the cutoff": {
        "filter_features_end": datetime(2025, 4, 14, 23)
    },
    "the smoothers start from a row known by the cutoff": {"smoother_start_end": None},
    "the embedded capacity was issued by the origin": {
        "capacity_issue_time": datetime(2025, 4, 14, 9, 30)
    },
    "every forecast hour has ENS weather": {"forecast_weather_missing": 2},
}


def _frame(row: dict) -> pl.DataFrame:
    return pl.DataFrame(
        [row],
        schema_overrides={
            "path_era5_end": pl.Datetime("us"),
            "smoother_start_end": pl.Datetime("us"),
        },
    )


def test_valid_gam_row_passes_every_rule():
    lookahead.check_frame(frame=_frame(_gam_row()), rules=lookahead.gam_rules())


@pytest.mark.parametrize("rule", sorted(GAM_BREAKS))
def test_each_gam_rule_catches_its_breach(rule):
    row = _gam_row() | GAM_BREAKS[rule]
    with pytest.raises(
        lookahead.LookaheadError, match=rule.replace("(", r"\(").replace(")", r"\)")
    ):
        lookahead.check_frame(frame=_frame(row), rules=lookahead.gam_rules())


def test_filter_rule_allows_an_empty_state_and_capacity_rule_the_exception():
    row = _gam_row() | {
        "states_used": 0,
        "filter_features_end": None,
        "filter_row_end": None,
        "capacity_from_archive": False,
        "capacity_issue_time": None,
    }
    frame = pl.DataFrame(
        [row],
        schema_overrides={
            "path_era5_end": pl.Datetime("us"),
            "filter_features_end": pl.Datetime("us"),
            "filter_row_end": pl.Datetime("us"),
            "capacity_issue_time": pl.Datetime("us"),
        },
    )
    lookahead.check_frame(frame=frame, rules=lookahead.gam_rules())


def test_the_twelve_o_clock_origin_has_its_own_limits():
    row = _gam_row() | {
        "origin": "12utc",
        "load1d_end": datetime(2025, 4, 14, 11),
        "load1d_publish_time": datetime(2025, 4, 14, 11, 30),
        "ens_available_at": datetime(2025, 4, 14, 11, 0),
    }
    lookahead.check_frame(frame=_frame(row), rules=lookahead.gam_rules())
    with pytest.raises(lookahead.LookaheadError):
        lookahead.check_frame(frame=_frame(row | {"origin": "09utc"}), rules=lookahead.gam_rules())


def test_benchmark_and_regional_rules():
    row = {
        "local_date": date(2025, 4, 15),
        "origin": "09utc",
        "fold_first_day": date(2025, 4, 1),
        "decision_time": datetime(2025, 4, 14, 9),
        "ndf_publish_time": datetime(2025, 4, 14, 8, 45),
        "debias_window_end": datetime(2025, 4, 13, 23),
        "last_week_publish_time": datetime(2025, 4, 8, 14),
        "climatology_train_end": datetime(2025, 3, 29),
        "lag_published_at": datetime(2025, 4, 12),
        "climatology_vintage": datetime(2025, 3, 28),
    }
    lookahead.check_frame(frame=pl.DataFrame([row]), rules=lookahead.benchmark_rules())
    lookahead.check_frame(frame=pl.DataFrame([row]), rules=lookahead.regional_rules())
    breaks = [
        ({"ndf_publish_time": datetime(2025, 4, 14, 9, 15)}, lookahead.benchmark_rules()),
        ({"debias_window_end": datetime(2025, 4, 14, 1)}, lookahead.benchmark_rules()),
        ({"climatology_train_end": datetime(2025, 3, 30)}, lookahead.benchmark_rules()),
        ({"lag_published_at": datetime(2025, 4, 14, 10)}, lookahead.regional_rules()),
        ({"climatology_vintage": datetime(2025, 3, 30)}, lookahead.regional_rules()),
    ]
    for change, rules in breaks:
        with pytest.raises(lookahead.LookaheadError):
            lookahead.check_frame(frame=pl.DataFrame([row | change]), rules=rules)


# ---------------------------------------------------------------------------------------------
# Population weights
# ---------------------------------------------------------------------------------------------


def _areas() -> tuple[pl.DataFrame, dict]:
    polygons = {
        "_A": shapely.box(500_000, 200_000, 600_000, 300_000),
        "_P": shapely.box(250_000, 800_000, 350_000, 900_000),
    }
    areas = pl.DataFrame(
        {
            "code": ["a1", "a2", "p1", "coast"],
            "nation": ["england_wales", "england_wales", "scotland", "england_wales"],
            "population": [300.0, 100.0, 50.0, 25.0],
            "easting": [550_000.0, 510_000.0, 300_000.0, 601_000.0],
            "northing": [250_000.0, 210_000.0, 850_000.0, 250_000.0],
        }
    )
    return areas, polygons


def test_output_areas_go_to_the_containing_area_else_the_nearest():
    areas, polygons = _areas()
    assigned = population.assign_groups(areas=areas, polygons=polygons)
    assert assigned["group"].to_list() == ["_A", "_A", "_P", "_A"]
    assert assigned["assigned_by"].to_list() == ["contains", "contains", "contains", "nearest"]


def test_population_weights_sum_to_one_per_series():
    areas, polygons = _areas()
    assigned = population.assign_groups(areas=areas, polygons=polygons)
    transformer = population.Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(
        assigned["easting"].to_numpy(), assigned["northing"].to_numpy()
    )
    cells = np.array(
        sorted({h3.str_to_int(h3.latlng_to_cell(a, o, 5)) for a, o in zip(lat, lon, strict=True)}),
        dtype=np.int64,
    )
    h3_table, era5 = population.build_weights(areas=assigned, allowed_cells=cells)
    for table, by in ((h3_table, "series_id"), (era5, "group")):
        sums = table.group_by(by).agg(pl.col("weight").sum())
        assert set(sums[by].to_list()) == {"_A", "_P", "GB"}
        assert np.allclose(sums["weight"].to_numpy(), 1.0)
    gb = era5.filter(pl.col("group") == "GB")
    assert np.isclose(gb["population"].sum(), 475.0)


def test_the_licence_area_extent_is_checked_on_the_vertices_not_the_grid_box():
    # A triangle from Land's End to Kent to Shetland. Its British National Grid box has an empty
    # north-east corner at 2.68 degrees east, which a check of the box's corners refused.
    triangle = shapely.Polygon([(100_000, 10_000), (655_000, 10_000), (300_000, 1_220_000)])
    population.check_extent(geometries=[triangle])
    beyond = shapely.box(500_000, 100_000, 700_000, 200_000)  # reaches about 2.3 degrees east
    with pytest.raises(ValueError, match="outside"):
        population.check_extent(geometries=[triangle, beyond])


def test_licence_area_lookup_rejects_a_mismatched_name(tmp_path):
    feature = {
        "type": "Feature",
        "properties": {"ID": 17, "Name": "_N"},
        "geometry": shapely.geometry.mapping(shapely.box(250_000, 800_000, 350_000, 900_000)),
    }
    path = tmp_path / "areas.geojson"
    path.write_text(
        json.dumps(
            {
                "type": "FeatureCollection",
                "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::27700"}},
                "features": [feature],
            }
        )
    )
    with pytest.raises(ValueError, match="named _N, not _P"):
        population.licence_areas(path=path)


def _dbf(*, fields: list[tuple[str, int]], rows: list[tuple[str, ...]]) -> bytes:
    """Build a minimal dBase III table of character fields."""
    import struct

    header_bytes = 32 + 32 * len(fields) + 1
    record_bytes = 1 + sum(width for _, width in fields)
    out = bytearray(
        struct.pack("<BBBBIHH20x", 3, 124, 5, 19, len(rows), header_bytes, record_bytes)
    )
    for name, width in fields:
        out += struct.pack("<11sc4xB15x", name.encode(), b"C", width)
    out += b"\r"
    for row in rows:
        out += b" " + b"".join(
            value.rjust(width).encode() for value, (_, width) in zip(row, fields, strict=True)
        )
    return bytes(out + b"\x1a")


def test_scottish_output_areas_join_counts_to_population_weighted_centroids(monkeypatch):
    import io
    import zipfile

    fetch = pytest.importorskip("e00793_fetch")
    monkeypatch.setattr(fetch, "EXPECTED_OA_SCOTLAND", 2)
    monkeypatch.setattr(fetch, "SCOTLAND_POPULATION_RANGE", (200, 300))
    fields = [("code", 9), ("Popcount", 10), ("easting", 6), ("northing", 7)]
    table = _dbf(
        fields=fields,
        rows=[("S00000001", "120", "393865", "806312"), ("S00000002", "131", "325000", "674000")],
    )
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr(fetch.SCOTLAND_CENTROID_DBF, table)
    csv = b"OutputArea2022,UsualResidentPopulation\nS00000001,120\nS00000002,130\n"
    frame = fetch.scotland_output_areas(population_csv=csv, centroid_zip=archive.getvalue())
    assert frame.sort("code")["population"].to_list() == [120.0, 130.0]
    assert frame.sort("code")["easting"].to_list() == [393865.0, 325000.0]
    assert frame.filter(pl.col("population") != pl.col("shapefile_population")).height == 1
    bad_csv = csv + b"S00000003,10\n"
    with pytest.raises(RuntimeError, match="unmatched"):
        fetch.scotland_output_areas(population_csv=bad_csv, centroid_zip=archive.getvalue())


def test_licence_area_letters_cover_the_fourteen_groups():
    assert sorted(population.LICENCE_AREA_LETTERS.values()) == sorted(settings.GB_REGIONS)


def test_the_correction_window_ends_8_days_before_local_midnight():
    tables = pytest.importorskip("e00793_tables")
    target = date(2025, 7, 20)
    times = pl.datetime_range(
        datetime(2025, 6, 10), datetime(2025, 7, 12, 23), interval="1h", eager=True
    )
    differences = pl.DataFrame({"time": times}).with_columns(
        utc_day=pl.col("time").dt.date(),
        utc_hour=pl.col("time").dt.hour().cast(pl.Int8),
        **{f"difference_{name}": pl.lit(1.0) for name in tables.CORRECTED},
    )
    correction = tables.build_correction(differences=differences, days=[target])
    # Local midnight of 20 July is 23:00 UTC on 19 July, so ERA5 must end by 23:00 UTC on 11 July.
    assert correction["correction_window_end"].max() == datetime(2025, 7, 11, 23)
    by_hour = dict(correction.select("utc_hour", "correction_values").iter_rows())
    assert by_hour[22] == 28
    assert by_hour[23] == 27


# ---------------------------------------------------------------------------------------------
# Folds and the CPU line
# ---------------------------------------------------------------------------------------------


def test_the_eight_o_clock_origin_runs_april_to_september_only():
    eight = GB_793.origin(name="08utc")
    months = eight.fold_months(months=settings.GB.dev_months)
    assert {int(month[5:7]) for month in months} == {4, 5, 6, 7, 8, 9}
    assert GB_793.origin(name="09utc").fold_months(months=settings.GB.dev_months) == list(
        settings.GB.dev_months
    )
    assert len(settings.GB.dev_months) == 41


def test_the_era5_check_runs_on_twelve_consecutive_development_months():
    check = GB_793.era5_check_months
    assert len(check) == 12
    assert set(check) <= set(settings.GB.dev_months)
    index = [settings.GB.dev_months.index(month) for month in check]
    assert index == list(range(index[0], index[0] + 12))


def _fill_frame(*, rows: int, filled: int) -> pl.DataFrame:
    return pl.DataFrame({"weather_missing": [True] * filled + [False] * (rows - filled)})


def test_a_fold_refuses_more_forward_filled_weather_than_the_limit():
    fold = gam.GbFold(origin=GB_793.headline, month="2025-01", weather="ens")
    assert (
        gam.check_weather_fill(
            fold=fold,
            training=_fill_frame(rows=10_000, filled=5),
            updates=_fill_frame(rows=500, filled=0),
        )
        == 5
    )
    with pytest.raises(RuntimeError, match="forward-filled"):
        gam.check_weather_fill(
            fold=fold,
            training=_fill_frame(rows=10_000, filled=50),
            updates=_fill_frame(rows=500, filled=0),
        )


# ---------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------


def _score_root(tmp_path: Path, *, drop_gam_hour: bool = False) -> Path:
    """Write a two-month synthetic data folder: January (winter) and July (summer) 2025."""
    for folder in ("fits", "benchmarks", "tables"):
        (tmp_path / folder).mkdir()
    times = pl.concat(
        [
            pl.datetime_range(datetime(2025, 1, 1), datetime(2025, 1, 31, 23), "1h", eager=True),
            pl.datetime_range(datetime(2025, 7, 1), datetime(2025, 7, 31, 22), "1h", eager=True),
        ]
    ).alias("time")
    london = pl.col("time").dt.replace_time_zone("UTC").dt.convert_time_zone("Europe/London")
    base = pl.DataFrame({"time": times}).with_columns(
        local_date=london.dt.date(),
        local_hour=london.dt.hour(),
        summer_time=pl.col("time").dt.month() == 7,
        target=pl.lit(30_000.0),
    )
    base = base.with_columns(fold_month=pl.col("local_date").dt.strftime("%Y-%m")).filter(
        pl.col("fold_month").is_in(["2025-01", "2025-07"])
    )
    arms = {"last_week": 30_500.0, "climatology": 31_000.0, "neso_debiased": 30_200.0}
    headline = base.with_columns(
        neso=pl.lit(30_300.0), scored=pl.lit(value=True), **{k: pl.lit(v) for k, v in arms.items()}
    )
    headline.write_parquet(tmp_path / "benchmarks" / "national_09utc.parquet")
    # At 08:00 UTC NESO's day-ahead issue covers the whole day only in summer time.
    eight = base.with_columns(
        neso=pl.when(pl.col("summer_time")).then(pl.lit(30_400.0)),
        neso_debiased=pl.lit(None, dtype=pl.Float64),
        last_week=pl.lit(30_500.0),
        climatology=pl.lit(31_000.0),
        scored=pl.col("summer_time"),
    )
    eight.write_parquet(tmp_path / "benchmarks" / "national_08utc.parquet")
    fits = eight.filter(pl.col("fold_month") == "2025-07").select(
        "time", g=pl.lit(30_250.0), gk=pl.lit(30_100.0), temp=pl.lit(15.0)
    )
    if drop_gam_hour:
        fits = fits.slice(1)
    fits.write_parquet(tmp_path / "fits" / "gam_08utc.parquet")
    base.select("time", "local_date", "local_hour").write_parquet(
        tmp_path / "tables" / "national_hourly.parquet"
    )
    base.select(
        "time",
        t2m_c=pl.when(pl.col("time").dt.month() == 1).then(pl.lit(-1.0)).otherwise(pl.lit(18.0)),
        ssrd_w_m2=pl.lit(500.0) + pl.col("time").dt.day().cast(pl.Float64),
    ).write_parquet(tmp_path / "tables" / "era5_national.parquet")
    days = base["local_date"].unique().sort()
    pl.DataFrame(
        {"local_date": days, "public_holiday": days == date(2025, 1, 1), "bridge_day": False}
    ).write_parquet(tmp_path / "tables" / "calendar_daily.parquet")
    return tmp_path


def test_the_eight_o_clock_origin_scores_without_neso_and_keeps_a_summer_side_table(tmp_path):
    score = pytest.importorskip("e00793_score")
    root = _score_root(tmp_path)
    eight = GB_793.origin(name="08utc")
    rows = score.scored_rows(root=root, origin=eight)
    assert set(rows["fold_month"].unique()) == {"2025-07"}
    overall = score.metrics(rows=rows, arms=score.arms_of(origin=eight))
    assert "neso" not in overall["arm"].to_list()
    assert overall.filter(pl.col("arm") == "gk")["mae_mw"].item() == pytest.approx(100.0)
    side = score.neso_side_table(rows=rows)
    assert side["arm"].to_list() == ["gk", "g", "neso"]
    assert side["summer_time_share"].unique().to_list() == [1.0]
    assert side.filter(pl.col("arm") == "neso")["mae_mw"].item() == pytest.approx(400.0)


def test_a_missing_gam_forecast_on_a_scored_row_stops_the_scorer(tmp_path):
    score = pytest.importorskip("e00793_score")
    root = _score_root(tmp_path, drop_gam_hour=True)
    with pytest.raises(ValueError, match="lack a forecast"):
        score.scored_rows(root=root, origin=GB_793.origin(name="08utc"))


def test_the_slices_cover_the_plan(tmp_path):
    score = pytest.importorskip("e00793_score")
    root = _score_root(tmp_path)
    rows = score.scored_rows(root=root, origin=GB_793.origin(name="08utc"))
    winter = pl.read_parquet(root / "benchmarks" / "national_09utc.parquet").join(
        score.slice_columns(tables=root / "tables"), on="local_date", how="left"
    )
    masks = score.gb_slice_masks(rows=winter.with_columns(month=pl.col("fold_month")))
    assert {
        "all",
        "winter",
        "summer",
        "cold_below_0c",
        "coldest_tenth_of_days",
        "winter_weekdays",
        "bank_holidays",
        "christmas",
        "evening_peak",
        "sunniest_tenth_of_summer_middays",
    } <= set(masks)
    christmas = winter.filter(masks["christmas"])["local_date"].unique().to_list()
    assert christmas == [date(2025, 1, 1)]
    sunny = rows.filter(score.gb_slice_masks(rows=rows)["sunniest_tenth_of_summer_middays"])
    assert set(sunny["local_hour"].unique()) == {11, 12, 13}
    assert sunny["local_date"].n_unique() == 4
    sliced = score.slice_metrics(rows=rows, arms=score.arms_of(origin=GB_793.origin(name="08utc")))
    assert "cold_below_0c" not in sliced["slice"].to_list()


def test_the_moving_block_bootstrap_resamples_consecutive_months():
    score = pytest.importorskip("e00793_score")
    totals = np.array([10.0, 20.0, 30.0])
    hours = np.array([1.0, 1.0, 1.0])
    # With 3 months and blocks of 3, the only resample is the data itself.
    lower, upper = score.moving_block_bootstrap(
        totals=totals, hours=hours, block_months=3, level=95.0, n_resamples=200
    )
    assert lower == pytest.approx(20.0)
    assert upper == pytest.approx(20.0)
    totals = np.arange(41, dtype=float)
    lower, upper = score.moving_block_bootstrap(
        totals=totals, hours=np.ones(41), block_months=3, level=95.0, n_resamples=2000
    )
    assert lower < 20.0 < upper
    with pytest.raises(ValueError, match="fewer than one block"):
        score.moving_block_bootstrap(
            totals=totals[:2], hours=np.ones(2), block_months=3, level=95.0, n_resamples=10
        )


# ---------------------------------------------------------------------------------------------
# ERA5 download
# ---------------------------------------------------------------------------------------------


def test_the_era5_plan_has_one_request_per_variable_and_half_year_under_the_field_limit():
    era5 = pytest.importorskip("e00793_era5")
    chunks = era5.plan_chunks()
    assert len(chunks) == 44
    assert all(era5.expected_cost(chunk=chunk) <= era5.FIELD_LIMIT for chunk in chunks)
    assert all(chunk.first.year == chunk.last.year for chunk in chunks)
    assert chunks[0].first == date(2016, 1, 1)
    assert chunks[-1].last == date(2026, 11, 30)
    body = era5.request_body(chunk=chunks[-1])
    assert body["month"] == ["07", "08", "09", "10", "11"]
    assert body["year"] == ["2026"]
    assert len(body["variable"]) == 1


def test_the_era5_fetch_refuses_without_a_passing_review(tmp_path, monkeypatch):
    era5 = pytest.importorskip("e00793_era5")
    monkeypatch.setattr(era5, "DOWNLOAD_VERDICT", tmp_path / "era5_download_review.md")
    with pytest.raises(SystemExit, match="missing or does not pass"):
        era5.fetch(chunks=era5.plan_chunks()[:1])
    (tmp_path / "era5_download_review.md").write_text("Verdict: FAIL\n")
    with pytest.raises(SystemExit, match="missing or does not pass"):
        era5.fetch(chunks=era5.plan_chunks()[:1])


def test_the_era5_fetch_stops_above_the_stored_limit(tmp_path, monkeypatch):
    era5 = pytest.importorskip("e00793_era5")
    monkeypatch.setattr(era5, "stored_bytes", lambda: int(31e9))
    monkeypatch.setattr(era5, "CHUNK_DIR", tmp_path)
    chunk = era5.Chunk("t2m", date(2016, 1, 1), date(2016, 6, 30))
    with pytest.raises(RuntimeError, match="stop and ask"):
        era5.run_chunk(chunk=chunk, stop=threading.Event())


def test_the_era5_weighted_mean_uses_each_series_weights(tmp_path):
    era5 = pytest.importorskip("e00793_era5")
    pl.DataFrame(
        {
            "group": ["GB", "GB", "_A"],
            "latitude": [52.0, 52.25, 52.0],
            "longitude": [0.0, 0.0, 0.0],
            "weight": [0.25, 0.75, 1.0],
        }
    ).write_parquet(tmp_path / "weights.parquet")
    weights = era5.load_weights(path=tmp_path / "weights.parquet")
    hour = datetime(2025, 1, 1, 12, tzinfo=UTC)
    frame = pl.DataFrame(
        {
            "time": [hour] * 3,
            "latitude": [52.0, 52.25, 52.5],
            "longitude": [0.0, 0.0, 0.0],
            "value": [3600.0, 7200.0, 99.0],
            "expver": ["0001"] * 3,
        }
    )
    out = era5.weighted_chunk(frame=frame, weights=weights, variable="ssrd").sort("series_id")
    assert out["series_id"].to_list() == ["GB", "_A"]
    assert out["ssrd_w_m2"].to_list() == pytest.approx([1.75, 1.0])
    assert out["time"].to_list() == [datetime(2025, 1, 1, 12)] * 2
    with pytest.raises(ValueError, match="weighted points found"):
        era5.weighted_chunk(frame=frame.slice(1), weights=weights, variable="ssrd")


def _era5_chunk_frame(*, era5, chunk, value: float) -> pl.DataFrame:
    """A full chunk on the requested box with one value everywhere."""
    north, west, south, east = era5.AREA_NORTH_WEST_SOUTH_EAST
    start = datetime.combine(chunk.first, datetime.min.time(), tzinfo=UTC)
    times = [start + timedelta(hours=hour) for hour in range(chunk.n_hours)]
    grid = [
        (lat, lon)
        for lat in np.linspace(south, north, era5.LATITUDES)
        for lon in np.linspace(west, east, era5.LONGITUDES)
    ]
    return pl.DataFrame(
        {
            "time": [t for t in times for _ in grid],
            "latitude": [lat for _ in times for lat, _ in grid],
            "longitude": [lon for _ in times for _, lon in grid],
            "value": [value] * (len(times) * len(grid)),
            "expver": ["0001"] * (len(times) * len(grid)),
        }
    )


@pytest.mark.parametrize(("value", "passes"), [(-1.9, True), (-10.0, True), (-10.5, False)])
def test_the_era5_check_accepts_tiny_negative_radiation_down_to_the_floor(value, passes):
    era5 = pytest.importorskip("e00793_era5")
    chunk = era5.Chunk("ssrd", date(2016, 7, 1), date(2016, 7, 1))
    frame = _era5_chunk_frame(era5=era5, chunk=chunk, value=value)
    if passes:
        assert era5.check_chunk(frame=frame, chunk=chunk)["minimum"] == pytest.approx(value)
    else:
        with pytest.raises(ValueError, match="values span"):
            era5.check_chunk(frame=frame, chunk=chunk)


def test_the_era5_build_clips_negative_radiation_and_leaves_the_rest_unchanged(
    tmp_path, monkeypatch
):
    era5 = pytest.importorskip("e00793_era5")
    pl.DataFrame(
        {
            "group": ["GB", "GB"],
            "latitude": [52.0, 52.25],
            "longitude": [0.0, 0.0],
            "weight": [0.5, 0.5],
        }
    ).write_parquet(tmp_path / "weights.parquet")
    weights = era5.load_weights(path=tmp_path / "weights.parquet")
    hours = [datetime(2016, 7, 1, hour, tzinfo=UTC) for hour in range(3)]
    frame = pl.DataFrame(
        {
            "time": [hour for hour in hours for _ in range(2)],
            "latitude": [52.0, 52.25] * 3,
            "longitude": [0.0, 0.0] * 3,
            "value": pl.Series([-1.9, 3600.0, 0.0, 7.25, 1234.5, 3312640.0], dtype=pl.Float32),
            "expver": ["0001"] * 6,
        }
    )
    clipped = era5.weighted_chunk(frame=frame, weights=weights, variable="ssrd").sort("time")
    unclipped = era5.weighted_chunk(
        frame=frame.with_columns(pl.col("value").clip(lower_bound=0.0)),
        weights=weights,
        variable="ssrd",
    ).sort("time")
    assert clipped.equals(unclipped)
    assert clipped["ssrd_w_m2"][0] == pytest.approx(3600.0 * 0.5 / 3600)
    hand = [0.5 * (0.0 + 7.25) / 3600, 0.5 * (1234.5 + 3312640.0) / 3600]
    np.testing.assert_allclose(clipped["ssrd_w_m2"][1:].to_numpy(), hand, rtol=1e-12)
    cold = frame.with_columns(value=pl.Series([-1.5, 2.0] * 3, dtype=pl.Float32))
    t2m = era5.weighted_chunk(frame=cold, weights=weights, variable="t2m")
    assert not era5.BY_NAME["t2m"].clip_negative
    np.testing.assert_allclose(
        t2m[era5.BY_NAME["t2m"].output_name].to_numpy(),
        0.25 * era5.BY_NAME["t2m"].scale,
        rtol=1e-6,
    )
    path = tmp_path / "chunk.parquet"
    frame.write_parquet(path)
    chunk = era5.Chunk("ssrd", date(2016, 7, 1), date(2016, 7, 1))
    monkeypatch.setattr(era5.Chunk, "path", property(lambda _: path))
    counts = era5.negative_cells(chunks=[chunk], variable="ssrd")
    assert counts["negative_cell_hours"] == 1
    assert counts["minimum"] == pytest.approx(-1.9)


def test_the_925_hpa_store_must_hold_members_0_to_50_in_order(tmp_path, monkeypatch):
    ens = pytest.importorskip("e00793_ens")
    import xarray as xr

    monkeypatch.setattr(ens, "T925_DIR", tmp_path)
    init = datetime(2024, 9, 5)
    members = np.arange(1, ens.MEMBERS + 1)
    xr.Dataset(
        {
            ens.T925_VARIABLE: (
                ("lead_time", "ensemble_member", "latitude", "longitude"),
                np.full((2, members.size, 1, 1), 270.0),
            )
        },
        coords={
            "lead_time": [0, 3],
            "ensemble_member": members,
            "latitude": [52.0],
            "longitude": [0.0],
        },
    ).to_zarr(tmp_path / f"{init:%Y%m%dT%H}.zarr", consolidated=True, zarr_format=2)
    with pytest.raises(RuntimeError, match="925 hPa members"):
        ens.t925_stamps(init=init, era5_weights=pl.DataFrame())


def test_the_era5_fetch_refuses_more_than_two_requests_in_flight(tmp_path, monkeypatch):
    era5 = pytest.importorskip("e00793_era5")
    verdict = tmp_path / "era5_download_review.md"
    verdict.write_text("Verdict\n\nPASS\n")
    monkeypatch.setattr(era5, "DOWNLOAD_VERDICT", verdict)
    for in_flight in (0, 3):
        with pytest.raises(SystemExit, match="--max-requests must be 1 to 2"):
            era5.fetch(chunks=era5.plan_chunks()[:1], in_flight=in_flight)


class _QueuedJob:
    """A CDS job that never becomes ready, recording whether it was deleted."""

    def __init__(self, deleted: list[str]) -> None:
        self.request_id = "job-1"
        self.results_ready = False
        self._deleted = deleted

    def delete(self) -> None:
        self._deleted.append(self.request_id)


def test_a_sigterm_deletes_the_queued_cds_job_and_submits_no_more(tmp_path, monkeypatch):
    era5 = pytest.importorskip("e00793_era5")
    verdict = tmp_path / "era5_download_review.md"
    verdict.write_text("Verdict\n\nPASS\n")
    monkeypatch.setattr(era5, "DOWNLOAD_VERDICT", verdict)
    monkeypatch.setattr(era5, "CHUNK_DIR", tmp_path / "chunks")
    monkeypatch.setattr(era5, "RECORD_DIR", tmp_path / "records")
    monkeypatch.setattr(era5, "SCRATCH_DIR", tmp_path / "scratch")
    monkeypatch.setattr(era5, "stored_bytes", lambda: 0)
    submitted: list[dict[str, object]] = []
    deleted: list[str] = []

    class FakeClient:
        def submit(self, collection, request) -> _QueuedJob:
            submitted.append(request)
            return _QueuedJob(deleted)

    timer = threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGTERM))
    timer.start()
    try:
        with pytest.raises(SystemExit, match="stopped by a signal"):
            era5.fetch(chunks=era5.plan_chunks()[:3], in_flight=1, client_factory=FakeClient)
    finally:
        timer.cancel()
    assert len(submitted) == 1
    assert deleted == ["job-1"]
    assert not list((tmp_path / "records").glob("*.json"))


def _t925_box(*, leads: int = 25, value: float = 5.0) -> xr.DataArray:
    sizes = dict(dynamical.EXPECTED_SIZES) | {"lead_time": leads}
    return xr.DataArray(
        np.full(tuple(sizes.values()), value, dtype=np.float32),
        dims=tuple(sizes),
        coords={"lead_time": np.arange(leads) * np.timedelta64(3, "h")},
    )


def test_a_valid_925_hpa_run_passes_validation():
    dynamical.validate_run(subset=_t925_box(), run=datetime(2025, 1, 1))


@pytest.mark.parametrize(
    ("box", "problem"),
    [
        (_t925_box(leads=24), "shape"),
        (_t925_box(value=float("nan")), "NaN"),
        (_t925_box(value=280.0), "values span"),
    ],
)
def test_a_bad_925_hpa_run_is_refused(box, problem):
    with pytest.raises(ValueError, match=problem):
        dynamical.validate_run(subset=box, run=datetime(2025, 1, 1))


def test_the_925_hpa_lineage_counts_the_missing_runs_and_carries_the_attribution(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(dynamical, "T925_DIR", tmp_path)
    (tmp_path / "20250101T00.zarr").mkdir()
    (tmp_path / "20250101T00.zarr" / "zarr.json").write_text("{}")
    dynamical.write_product_notes(missing=[datetime(2024, 1, 3)], transferred=28_000_000)
    lineage = json.loads((tmp_path / "lineage.json").read_text())
    assert lineage["runs_missing_from_store_count"] == 1
    assert lineage["runs_missing_from_store"] == ["2024-01-03"]
    assert lineage["runs"] == 1
    assert lineage["attribution"] == (
        "ECMWF IFS ENS forecast data processed by dynamical.org from ECMWF Open Data."
    )
    assert "CC-BY-4.0" in lineage["licence"]
    assert (tmp_path / "README.md").exists()
    assert not list(tmp_path.glob("*.partial"))


# ---------------------------------------------------------------------------------------------
# Tables: the day-ahead fallback, the clock check, and the sealed months
# ---------------------------------------------------------------------------------------------


def test_an_hour_with_no_run_one_day_before_reads_the_run_two_days_before():
    tables = pytest.importorskip("e00793_tables")
    ens = pl.DataFrame(
        [
            {
                "init_time": init,
                "valid_time": init + timedelta(hours=lead),
                "temperature_2m_mean": float(init.day),
                "downward_short_wave_radiation_flux_surface_mean": 0.0,
            }
            # The production table has no run on 2024-01-03.
            for init in (datetime(2024, 1, 2), datetime(2024, 1, 4))
            for lead in range(72)
        ]
    )
    correction = pl.DataFrame(
        {"local_date": [date(2024, 1, 4), date(2024, 1, 5)]},
    ).join(pl.DataFrame({"utc_hour": pl.int_range(0, 24, eager=True).cast(pl.Int8)}), how="cross")
    correction = correction.with_columns(
        correction_temperature_2m=pl.lit(0.5),
        correction_downward_short_wave_radiation_flux_surface=pl.lit(0.0),
        correction_values=pl.lit(20, dtype=pl.UInt32),
        correction_window_end=pl.lit(datetime(2023, 12, 27)),
    )
    day_ahead = tables.build_day_ahead(ens=ens, correction=correction)
    jan_4 = day_ahead.filter(pl.col("time").dt.date() == date(2024, 1, 4))
    jan_5 = day_ahead.filter(pl.col("time").dt.date() == date(2024, 1, 5))
    assert jan_4.height == 24
    assert jan_4["day_ahead_fallback"].all()
    assert jan_4["day_ahead_init_time"].unique().to_list() == [datetime(2024, 1, 2)]
    assert jan_4["t2m_c_day_ahead"].unique().to_list() == [1.5]
    assert not jan_5["day_ahead_fallback"].any()
    assert jan_5["day_ahead_init_time"].unique().to_list() == [datetime(2024, 1, 4)]


def _clock_issues(*, gaps: dict[tuple[int, bool], int]) -> pl.DataFrame:
    rows = []
    for (year, summer), minutes in gaps.items():
        issue = datetime(year, 7 if summer else 1, 10, 11, 12)
        rows.append(
            {
                "issue_time": issue,
                "summer_time": summer,
                "first_end": issue + timedelta(minutes=minutes),
            }
        )
    return pl.DataFrame(rows)


def test_the_clock_check_runs_per_year():
    ok = {(2024, True): 18, (2024, False): 18, (2025, True): 18, (2025, False): 18}
    assert sources.check_issue_clock(issues=_clock_issues(gaps=ok)) == timedelta(minutes=18)
    # One year in a different convention fails, though the medians over all years agree.
    one_bad = ok | {(2026, True): 78, (2026, False): 18}
    with pytest.raises(ValueError, match="2026"):
        sources.check_issue_clock(issues=_clock_issues(gaps=one_bad))
    # A year with issues in one season only is skipped.
    partial = ok | {(2026, False): 78}
    sources.check_issue_clock(issues=_clock_issues(gaps=partial))


def test_a_local_time_skipped_by_the_spring_clock_change_reads_one_hour_later():
    frame = pl.DataFrame(
        {"local": [datetime(2025, 3, 30, 1, 12), datetime(2025, 10, 26, 1, 12)]}
    ).with_columns(
        utc=sources.london_time(local=pl.col("local"))
        .dt.convert_time_zone("UTC")
        .dt.replace_time_zone(None)
    )
    # 01:12 on 30 March is read as 02:12 BST; 01:12 on 26 October as its later, GMT instance.
    assert frame["utc"].to_list() == [datetime(2025, 3, 30, 1, 12), datetime(2025, 10, 26, 1, 12)]


def test_the_tables_refuse_a_last_day_in_the_sealed_months(monkeypatch):
    tables = pytest.importorskip("e00793_tables")
    monkeypatch.setattr(sys, "argv", ["e00793_tables.py", "--last-day", "2026-06-01", "--smoke"])
    with pytest.raises(SystemExit):
        tables.main()


def test_two_writers_of_the_same_chunk_never_rename_each_others_partial_file(tmp_path):
    fetch_module = pytest.importorskip("e00793_fetch")
    path = tmp_path / "19000.parquet"
    frame = pl.DataFrame({"code": ["E00000001"], "easting": [1.0], "northing": [2.0]})
    barrier = threading.Barrier(4)
    errors: list[BaseException] = []

    def write() -> None:
        try:
            for _ in range(20):
                barrier.wait()
                fetch_module.write_parquet_atomic(frame=frame, path=path)
        except BaseException as error:  # noqa: BLE001  # the test reports any writer's failure
            errors.append(error)

    writers = [threading.Thread(target=write) for _ in range(4)]
    for writer in writers:
        writer.start()
    for writer in writers:
        writer.join()
    assert errors == []
    assert pl.read_parquet(path).equals(frame)
    assert not list(tmp_path.glob("*.partial"))


def test_the_paged_fetch_requests_each_page_once(tmp_path):
    fetch_module = pytest.importorskip("e00793_fetch")
    requested: list[str] = []
    lock = threading.Lock()

    def page(key: str) -> pl.DataFrame:
        with lock:
            requested.append(key)
        return pl.DataFrame({"offset": [int(key)]})

    rows = fetch_module._paged(
        cache_dir=tmp_path, total=2_500, page=1_000, fetch=page, label="test"
    )
    assert sorted(requested, key=int) == ["0", "1000", "2000"]
    assert rows["offset"].to_list() == [0, 1000, 2000]


class _FakeSubset:
    def __init__(self, box: xr.DataArray) -> None:
        self._box = box

    def load(self) -> xr.DataArray:
        return self._box


def _fake_925_store(*, monkeypatch, tmp_path, runs, bad=()) -> Path:
    verdict = tmp_path / "t925_download_review.md"
    verdict.write_text("Verdict\n\nPASS\n")
    store_dir = tmp_path / "t925"
    monkeypatch.setattr(dynamical, "DOWNLOAD_VERDICT", verdict)
    monkeypatch.setattr(dynamical, "T925_DIR", store_dir)
    monkeypatch.setattr(dynamical, "TRANSFER_LEDGER", store_dir / "transfer.json")

    class Repository:
        def readonly_session(self, branch) -> object:
            return type("Session", (), {"store": None})()

    dataset = {"init_time": xr.DataArray(np.array(runs, dtype="datetime64[us]"))}
    monkeypatch.setattr(dynamical, "open_repository", Repository)
    monkeypatch.setattr(dynamical.xr, "open_zarr", lambda store, consolidated: dataset)
    monkeypatch.setattr(dynamical, "requested_bytes", lambda session, dataset, run: 10)
    monkeypatch.setattr(
        dynamical,
        "run_subset",
        lambda dataset, run: _FakeSubset(_t925_box(value=99.0 if run in bad else 5.0)),
    )
    return store_dir


@pytest.mark.filterwarnings("ignore:Consolidated metadata")
def test_the_925_hpa_fetch_runs_workers_in_parallel_and_skips_stores_on_disk(tmp_path, monkeypatch):
    runs = [datetime(2025, 1, day) for day in range(1, 7)]
    store_dir = _fake_925_store(monkeypatch=monkeypatch, tmp_path=tmp_path, runs=runs)
    (store_dir / "20250101T00.zarr").mkdir(parents=True)  # written by the running fetch
    dynamical.fetch(runs=runs, workers=3)
    assert len(list(store_dir.glob("*.zarr"))) == 6
    ledger = json.loads((store_dir / "transfer.json").read_text())
    assert ledger["transferred_bytes"] == 50
    assert ledger["runs_downloaded"] == 6
    assert not list(store_dir.glob("*.partial"))


@pytest.mark.filterwarnings("ignore:Consolidated metadata")
def test_the_925_hpa_fetch_stops_at_the_transfer_cap_with_several_workers(tmp_path, monkeypatch):
    runs = [datetime(2025, 1, day) for day in range(1, 7)]
    store_dir = _fake_925_store(monkeypatch=monkeypatch, tmp_path=tmp_path, runs=runs)
    monkeypatch.setattr(dynamical, "TRANSFER_CAP_BYTES", 25)
    with pytest.raises(RuntimeError, match="a cap is reached"):
        dynamical.fetch(runs=runs, workers=3)
    # Runs start only while the running total is at or below the cap: 0, 10, and 20 bytes.
    assert len(list(store_dir.glob("*.zarr"))) == 3


@pytest.mark.filterwarnings("ignore:Consolidated metadata")
def test_the_925_hpa_fetch_refuses_a_bad_run_and_too_many_workers(tmp_path, monkeypatch):
    runs = [datetime(2025, 1, day) for day in range(1, 4)]
    store_dir = _fake_925_store(
        monkeypatch=monkeypatch, tmp_path=tmp_path, runs=runs, bad=(datetime(2025, 1, 2),)
    )
    with pytest.raises(ValueError, match="values span"):
        dynamical.fetch(runs=runs, workers=2)
    assert not (store_dir / "20250102T00.zarr").exists()
    with pytest.raises(ValueError, match="--workers must be 1 to 8"):
        dynamical.fetch(runs=runs, workers=9)


def test_neso_dates_parse_with_two_and_four_digit_years():
    frame = pl.DataFrame(
        {"d": ["29-Oct-23", "29-OCT-2023", "2023-10-29", "29/10/23", "29/10/2023"]}
    ).select(day=sources.parse_dates(column="d"))
    assert frame["day"].to_list() == [date(2023, 10, 29)] * 5


def test_historic_demand_refuses_a_date_before_the_earliest_year(tmp_path):
    path = tmp_path / "historic.parquet"
    pl.DataFrame(
        {
            "SETTLEMENT_DATE": ["0023-01-01"],
            "SETTLEMENT_PERIOD": ["1"],
            "ND": ["1"],
            "TSD": ["1"],
            "EMBEDDED_SOLAR_GENERATION": ["0"],
            "EMBEDDED_SOLAR_CAPACITY": ["0"],
        }
    ).write_parquet(path)
    with pytest.raises(ValueError, match="parse before 2001"):
        sources.read_historic_demand(path=path)


def test_historic_demand_refuses_a_date_after_next_year(tmp_path):
    path = tmp_path / "historic.parquet"
    late = f"{sources.latest_neso_year() + 1}-01-01"
    pl.DataFrame(
        {
            "SETTLEMENT_DATE": [late],
            "SETTLEMENT_PERIOD": ["1"],
            "ND": ["1"],
            "TSD": ["1"],
            "EMBEDDED_SOLAR_GENERATION": ["0"],
            "EMBEDDED_SOLAR_CAPACITY": ["0"],
        }
    ).write_parquet(path)
    with pytest.raises(ValueError, match=f"parse after {sources.latest_neso_year()}"):
        sources.read_historic_demand(path=path)


# ---------------------------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------------------------


def _toy_agv() -> pl.DataFrame:
    """Return one group's AGV from January 2024 to January 2025 in `read_agv`'s layout.

    Run II is published a day after each settlement date and run SF 14 days after; SF reads
    100 MW more than II.
    """
    times = pl.datetime_range(
        datetime(2024, 1, 1), datetime(2025, 1, 31, 23, 30), "30m", eager=True
    ).alias("time")
    base = pl.DataFrame({"time": times}).with_columns(
        gsp_group=pl.lit("_A"),
        net_mw=1_000.0 + pl.col("time").dt.hour().cast(pl.Float64) * 10.0,
    )
    runs = [
        base.with_columns(
            settlement_run=pl.lit(run),
            cdca_run_number=pl.lit(number),
            net_mw=pl.col("net_mw") + extra,
            published_at=pl.col("time").dt.truncate("1d") + pl.duration(days=delay),
        )
        for run, number, extra, delay in (("II", 1, 0.0, 1), ("SF", 2, 100.0, 14))
    ]
    return pl.concat(runs)


def test_the_regional_scores_read_the_columns_the_regional_benchmarks_write(tmp_path, monkeypatch):
    import dataclasses

    tables = pytest.importorskip("e00793_tables")
    benchmarks = pytest.importorskip("e00793_benchmarks")
    score = pytest.importorskip("e00793_score")
    monkeypatch.setattr(
        tables,
        "GB_PATHS",
        dataclasses.replace(tables.GB_PATHS, gsp_estimates=tmp_path / "no_estimates.parquet"),
    )
    agv = _toy_agv()
    origin = GB_793.headline
    (tmp_path / "tables").mkdir()
    (tmp_path / "benchmarks").mkdir()
    tables.build_regional(agv=agv).write_parquet(tmp_path / "tables" / "regional_hourly.parquet")
    days = [date(2025, 1, day) for day in range(1, 32)]
    tables.build_regional_last_week(agv=agv, origin=origin, days=days).write_parquet(
        tmp_path / "tables" / f"regional_last_week_{origin.name}.parquet"
    )
    frame = benchmarks.regional_benchmarks(
        origin=origin, months=["2025-01"], agv=agv, tables=tmp_path / "tables"
    )
    frame.write_parquet(tmp_path / "benchmarks" / f"regional_{origin.name}.parquet")
    scores = score.regional_scores(root=tmp_path, origin=origin.name)
    sf = scores.filter(pl.col("slice") == "sf")
    assert set(sf["arm"].to_list()) == {"last_week", "climatology"}
    assert sf["gsp_group"].unique().to_list() == ["_A"]
    # At 09:00 UTC the day 7 days back is published only as II, 100 MW below SF.
    assert sf.filter(pl.col("arm") == "last_week")["mae_mw"].item() == pytest.approx(100.0)


def _toy_forecasts() -> pl.DataFrame:
    """Return two years of hourly rows; NESO's forecast starts in the second year."""
    times = pl.datetime_range(
        datetime(2023, 1, 1), datetime(2024, 12, 31, 23), "1h", eager=True
    ).alias("time")
    return pl.DataFrame({"time": times}).with_columns(
        local_date=pl.col("time").dt.date(),
        local_hour=pl.col("time").dt.hour(),
        target=30_000.0 + pl.col("time").dt.ordinal_day().cast(pl.Float64),
        neso=pl.when(pl.col("time") >= datetime(2024, 1, 1)).then(
            30_100.0 + (pl.col("time").dt.day() % 7).cast(pl.Float64) * 20.0
        ),
    )


def _debiased_on_every_day(*, forecasts: pl.DataFrame) -> pl.DataFrame:
    """Return `debiased` as written without the first-forecast restriction (the reference)."""
    errors = forecasts.filter(pl.col("target").is_not_null() & pl.col("neso").is_not_null()).select(
        "local_hour",
        error_date="local_date",
        error=pl.col("neso") - pl.col("target"),
        error_end=pl.col("time") + pl.duration(hours=1),
    )
    windows = (
        forecasts.select("local_date", "local_hour")
        .unique()
        .join(errors, on="local_hour", how="inner")
        .filter(
            pl.col("error_date").is_between(
                pl.col("local_date")
                - pl.duration(days=GB_793.debias_gap_days + GB_793.lookback_days - 1),
                pl.col("local_date") - pl.duration(days=GB_793.debias_gap_days),
            )
        )
    )
    bias = windows.group_by("local_date", "local_hour").agg(
        bias=pl.when(pl.len() >= GB_793.min_lookback_values).then(pl.col("error").mean()),
        debias_window_end=pl.col("error_end").max(),
    )
    return forecasts.join(bias, on=["local_date", "local_hour"], how="left").with_columns(
        neso_debiased=pl.col("neso") - pl.col("bias")
    )


def test_debiasing_from_the_first_forecast_changes_no_value():
    benchmarks = pytest.importorskip("e00793_benchmarks")
    forecasts = _toy_forecasts()
    fast = benchmarks.debiased(forecasts=forecasts).sort("time")
    reference = _debiased_on_every_day(forecasts=forecasts).sort("time")
    assert fast.equals(reference)
    assert fast.filter(pl.col("time") < datetime(2024, 1, 1))["neso_debiased"].null_count() == (
        fast.filter(pl.col("time") < datetime(2024, 1, 1)).height
    )
    assert fast["neso_debiased"].is_not_null().sum() > 0


def test_smoke_and_sealed_together_are_refused():
    gate = pytest.importorskip("e00793_gate")
    with pytest.raises(SystemExit) as refused:
        gate.check_months(months=["2025-01"], sealed=True, smoke=True)
    assert refused.value.code == gate.EXIT_GATE
    gate.check_months(months=["2025-01"], sealed=False, smoke=True)


def _fake_ens_run(
    *, tmp_path: Path, init: datetime, with_tcc: bool
) -> tuple[list[str], pl.DataFrame]:
    """Write a fake production ENS run on two H3 cells, and weights giving every series both."""
    import h3 as h3lib

    ens = pytest.importorskip("e00793_ens")
    cells = [h3lib.str_to_int(h3lib.latlng_to_cell(lat, -1.5, 5)) for lat in (52.0, 53.0)]
    leads = np.arange(0, settings.GB.ens_max_lead_hours + 1, settings.GB.ens_step_hours)
    rows = []
    rng = np.random.default_rng(seed=0)
    for lead in leads:
        for member in range(ens.MEMBERS):
            for cell in cells:
                values = {
                    "temperature_2m": 280.0 + rng.normal(),
                    "dew_point_temperature_2m": 276.0,
                    "downward_short_wave_radiation_flux_surface": 0.0 if lead == 0 else 150.0,
                    "downward_long_wave_radiation_flux_surface": 0.0 if lead == 0 else 300.0,
                    "wind_u_10m": 3.0,
                    "wind_v_10m": 1.0,
                    "wind_u_100m": 6.0,
                    "wind_v_100m": 2.0,
                    "precipitation_surface": 0.0,
                }
                if with_tcc:
                    values["total_cloud_cover_atmosphere"] = 0.5
                rows.append(
                    {
                        "h3_index": cell,
                        "ensemble_member": member,
                        "valid_time": datetime(init.year, init.month, init.day, tzinfo=UTC)
                        + timedelta(hours=int(lead)),
                        **values,
                    }
                )
    path = tmp_path / f"run_{'with' if with_tcc else 'without'}.parquet"
    pl.DataFrame(rows).with_columns(pl.col("h3_index").cast(pl.UInt64)).write_parquet(path)
    weights = pl.DataFrame(
        {
            "series_id": [series for series in ens.SERIES_IDS for _ in cells],
            "h3_index": [cell for _ in ens.SERIES_IDS for cell in cells],
            "weight": [0.5 for _ in ens.SERIES_IDS for _ in cells],
        }
    ).with_columns(pl.col("h3_index").cast(pl.UInt64))
    return [str(path)], weights


@pytest.mark.parametrize("with_tcc", [False, True])
def test_a_run_without_cloud_cover_is_flagged_and_a_run_with_it_is_not(
    tmp_path, monkeypatch, with_tcc
):
    ens = pytest.importorskip("e00793_ens")
    monkeypatch.setattr(ens, "T925_DIR", tmp_path / "no_925")
    init = datetime(2024, 6, 1)
    files, weights = _fake_ens_run(tmp_path=tmp_path, init=init, with_tcc=with_tcc)
    frame = ens.reduce_run(
        init=init,
        files=files,
        weights=weights,
        era5_weights=pl.DataFrame(),
        centres=ens.series_centres(weights=weights),
    )
    assert frame[ens.MISSING_TCC].to_list() == [not with_tcc] * frame.height
    cloud = frame["total_cloud_cover_atmosphere_mean"]
    assert cloud.is_nan().all() if not with_tcc else not cloud.is_nan().any()
    assert not frame["temperature_2m_mean"].is_nan().any()


def test_a_run_missing_a_required_variable_is_refused(tmp_path):
    ens = pytest.importorskip("e00793_ens")
    files, weights = _fake_ens_run(tmp_path=tmp_path, init=datetime(2024, 6, 1), with_tcc=True)
    pl.read_parquet(files[0]).drop("wind_u_10m").write_parquet(files[0])
    with pytest.raises(RuntimeError, match="lack"):
        ens.regional_stamps(files=files, init=datetime(2024, 6, 1), weights=weights)


def _reduce(*, ens, files: list[str], weights: pl.DataFrame, init: datetime) -> pl.DataFrame:
    """Reduce a fake run with no 925 hPa store."""
    return ens.reduce_run(
        init=init,
        files=files,
        weights=weights,
        era5_weights=pl.DataFrame(),
        centres=ens.series_centres(weights=weights),
    )


def test_a_run_with_and_without_cloud_cover_gives_the_same_rows_and_temperatures(
    tmp_path, monkeypatch
):
    ens = pytest.importorskip("e00793_ens")
    monkeypatch.setattr(ens, "T925_DIR", tmp_path / "no_925")
    init = datetime(2024, 6, 1)
    with_files, weights = _fake_ens_run(tmp_path=tmp_path, init=init, with_tcc=True)
    without_files, _ = _fake_ens_run(tmp_path=tmp_path, init=init, with_tcc=False)
    with_tcc = _reduce(ens=ens, files=with_files, weights=weights, init=init)
    without_tcc = _reduce(ens=ens, files=without_files, weights=weights, init=init)
    assert with_tcc.height == without_tcc.height
    for column in ("temperature_2m_mean", "temperature_2m_spread"):
        np.testing.assert_array_equal(with_tcc[column].to_numpy(), without_tcc[column].to_numpy())


def test_a_member_with_a_missing_value_is_dropped_from_every_variable(tmp_path, monkeypatch):
    ens = pytest.importorskip("e00793_ens")
    init = datetime(2024, 9, 5)
    files, weights = _fake_ens_run(tmp_path=tmp_path, init=init, with_tcc=True)
    raw = pl.read_parquet(files[0])
    gap = (pl.col("ensemble_member") == 35) & (
        pl.col("valid_time") == datetime(2024, 9, 7, 12, tzinfo=UTC)
    )
    outlier = pl.col("ensemble_member") == 35
    raw.with_columns(
        pl.when(gap)
        .then(None)
        .otherwise(pl.col("precipitation_surface"))
        .alias("precipitation_surface"),
        pl.when(outlier).then(1000.0).otherwise(pl.col("temperature_2m")).alias("temperature_2m"),
    ).write_parquet(files[0])
    leads = np.arange(0, settings.GB.ens_max_lead_hours + 1, settings.GB.ens_step_hours)
    t925 = np.full((leads.size, ens.MEMBERS, len(ens.SERIES_IDS)), 1000.0)
    kept = [member for member in range(ens.MEMBERS) if member != 35]
    for rank, member in enumerate(kept):
        t925[:, member, :] = 270.0 + 2.0 * (rank % 2)
    monkeypatch.setattr(ens, "t925_stamps", lambda **_: t925)
    frame = _reduce(ens=ens, files=files, weights=weights, init=init)
    assert frame[ens.DROPPED_MEMBERS].to_list() == [1] * frame.height
    # 25 kept members at 270 K and 25 at 272 K: mean 271 K, spread exactly 1 K over 50 members.
    np.testing.assert_allclose(frame[f"{ens.T925_VARIABLE}_mean"].to_numpy(), 271.0, rtol=1e-6)
    np.testing.assert_allclose(frame[f"{ens.T925_VARIABLE}_spread"].to_numpy(), 1.0, rtol=1e-5)
    assert not frame["precipitation_surface_mean"].is_nan().any()
    assert (frame["temperature_2m_mean"].to_numpy() < 290.0).all()


def test_a_run_with_too_many_members_missing_is_refused(tmp_path):
    ens = pytest.importorskip("e00793_ens")
    init = datetime(2024, 9, 5)
    files, weights = _fake_ens_run(tmp_path=tmp_path, init=init, with_tcc=True)
    gap = pl.col("ensemble_member") <= ens.MAX_DROPPED_MEMBERS
    pl.read_parquet(files[0]).with_columns(
        pl.when(gap).then(None).otherwise(pl.col("wind_u_10m")).alias("wind_u_10m")
    ).write_parquet(files[0])
    with pytest.raises(RuntimeError, match="more than"):
        ens.regional_stamps(files=files, init=init, weights=weights)


def test_a_run_whose_members_are_not_numbered_0_to_50_is_refused(tmp_path):
    ens = pytest.importorskip("e00793_ens")
    init = datetime(2024, 9, 5)
    files, weights = _fake_ens_run(tmp_path=tmp_path, init=init, with_tcc=True)
    for path in files:
        pl.read_parquet(path).with_columns(pl.col("ensemble_member") + 1).write_parquet(path)
    with pytest.raises(RuntimeError, match=r"members \[1, 2, "):
        ens.regional_stamps(files=files, init=init, weights=weights)


def test_old_hourly_files_without_the_flag_read_as_not_missing(tmp_path):
    ens = pytest.importorskip("e00793_ens")
    base = {"init_time": [datetime(2024, 3, 1)], "temperature_2m_mean": [280.0]}
    pl.DataFrame(base).write_parquet(tmp_path / "20240301T00.parquet")
    pl.DataFrame(
        {"init_time": [datetime(2024, 4, 1)], "temperature_2m_mean": [281.0], "missing_tcc": [True]}
    ).write_parquet(tmp_path / "20240401T00.parquet")
    pl.DataFrame(
        {
            "init_time": [datetime(2024, 9, 5)],
            "temperature_2m_mean": [282.0],
            "missing_tcc": [True],
            "dropped_members": pl.Series([1], dtype=pl.Int16),
        }
    ).write_parquet(tmp_path / "20240905T00.parquet")
    frame = ens.read_ens_hourly(folder=tmp_path).sort("init_time").collect()
    assert frame["missing_tcc"].to_list() == [False, True, True]
    assert frame["dropped_members"].to_list() == [0, 0, 1]
    ens.write_lineage(folder=tmp_path)
    lineage = json.loads((tmp_path / ens.LINEAGE_NAME).read_text())
    assert lineage["runs_missing_tcc"] == 2
    assert lineage["first_run_missing_tcc"] == "2024-04-01"
    assert lineage["runs_with_dropped_members"] == {"2024-09-05": 1}


def _night_rows(*, n: int, solar: float) -> pl.DataFrame:
    """Rows of one local hour whose training `solar` is a constant, as at night."""
    rng = np.random.default_rng(seed=7)
    load1w = rng.normal(loc=30_000.0, scale=2_000.0, size=n)
    return pl.DataFrame(
        {
            "local_hour": [23] * n,
            "day_type": np.arange(n) % 8,
            "summer_time": np.arange(n) % 2 == 0,
            "load1w": load1w,
            "solar": [solar] * n,
            "target": 0.9 * load1w + rng.normal(scale=300.0, size=n),
        }
    )


def test_solar_clamp_holds_a_night_hour_at_its_training_value():
    terms = ("daytype_dls", "load1w", "f7")
    training = _night_rows(n=400, solar=0.0)
    model = gam.fit_hour(hour=23, rows=training, day_types=8, terms=terms)
    tests = _night_rows(n=5, solar=0.0).with_columns(solar=pl.Series([0.0, 0.001, 0.01, 0.0, 0.5]))
    clamped = gam.clamp_solar(training=training, rows=tests)
    assert clamped["solar"].to_list() == [0.0] * 5
    assert clamped["solar_clamped"].to_list() == [False, True, True, False, True]
    assert gam.clamp_counts(rows=clamped) == {23: 3}
    forecast = gam.effect_matrix(model=model, rows=clamped).sum(axis=1)
    at_zero = gam.effect_matrix(model=model, rows=tests.with_columns(solar=0.0)).sum(axis=1)
    unclamped = gam.effect_matrix(model=model, rows=tests).sum(axis=1)
    assert abs(unclamped[2] - at_zero[2]) > 1e5
    assert np.all(np.isfinite(forecast))
    np.testing.assert_array_equal(forecast, at_zero)


def test_solar_clamp_leaves_rows_inside_the_training_range():
    training = pl.DataFrame({"local_hour": [12, 12, 12], "solar": [1.0, 5.0, 9.0]})
    rows = pl.DataFrame({"local_hour": [12, 12, 12], "solar": [0.5, 4.0, 9.5]})
    clamped = gam.clamp_solar(training=training, rows=rows)
    assert clamped["solar"].to_list() == [1.0, 4.0, 9.0]
    assert clamped["solar_clamped"].to_list() == [True, False, True]


class _StopAtFit(Exception):
    """Raised by the fake `fit_and_filter` once it has captured its arguments."""


def _fold_rows(
    *, days: list[date], solar: list[float], night: list[float] | None = None
) -> pl.DataFrame:
    """Two local hours per day (3, night solar, zero by default; 12, varying), every feature.

    The capacity equals the scale, so `solar` equals the short-wave radiation in W/m².
    """
    night = night or [0.0]
    rows = []
    for k, day in enumerate(days):
        for hour, value in ((3, night[k % len(night)]), (12, solar[k % len(solar)])):
            stamp = datetime.combine(day, datetime.min.time()) + timedelta(hours=hour)
            rows.append(
                {
                    "time": stamp,
                    "local_date": day,
                    "local_hour": hour,
                    "features_end": stamp + timedelta(days=1),
                    "lockdown": False,
                    "weather_end": stamp,
                    **{column: 1.0 for column in gam.FEATURE_COLUMNS if column != "solar"},
                    "solar": value,
                    "solar_capacity_mw": GB_793.solar_capacity_scale_mw,
                }
            )
    return pl.DataFrame(rows)


def test_run_fold_hands_the_clamped_rows_to_the_fit(monkeypatch, tmp_path):
    fold = gam.GbFold(origin=GB_793.headline, month="2025-04", weather="ens")
    train_days = [date(2025, 3, 1) + timedelta(days=k) for k in range(10)]
    test_days = [date(2025, 4, 1), date(2025, 4, 2)]
    measured = _fold_rows(days=train_days, solar=[1.0, 5.0, 9.0])
    tests = _fold_rows(days=test_days, solar=[12.0]).with_columns(
        solar=pl.when(pl.col("local_hour") == 3).then(2.0).otherwise(pl.col("solar"))
    )
    monkeypatch.setattr(gam, "gb_features", lambda **_: measured)
    monkeypatch.setattr(gam, "forecast_rows", lambda **_: tests)
    monkeypatch.setattr(gam, "check_weather_fill", lambda **_: 0)
    monkeypatch.setattr(gam, "target_cutoff", lambda **_: datetime(2025, 3, 20))
    captured = {}

    def fake_fit(**kwargs: object) -> Never:
        captured.update(kwargs)
        raise _StopAtFit

    monkeypatch.setattr(gam, "fit_and_filter", fake_fit)
    with pytest.raises(_StopAtFit):
        gam.run_fold(tables=tmp_path, fold=fold, out_dir=tmp_path)
    seen = captured["tests"].sort("local_hour")
    assert seen["solar"].to_list() == [0.0, 0.0, 9.0, 9.0]
    assert seen["solar_unclamped"].to_list() == [2.0, 2.0, 12.0, 12.0]
    assert seen["solar_floored"].to_list() == [False] * 4
    assert seen["solar_clamped"].to_list() == [True] * 4
    assert seen["solar_constant_hour"].to_list() == [True, True, False, False]
    assert "solar_clamped" not in captured["updates"].columns


def test_the_forecast_range_guard_refuses_a_blown_up_forecast():
    frame = pl.DataFrame(
        {
            "time": [datetime(2025, 4, 20, 22), datetime(2025, 4, 20, 23)],
            "local_hour": [23, 0],
            "g": [30_000.0, 1.4e13],
            "gk": [30_000.0, 29_000.0],
        }
    )
    with pytest.raises(RuntimeError, match="1 g forecasts outside"):
        gam.check_forecast_range(frame=frame, name="test")
    gam.check_forecast_range(frame=frame.head(1), name="test")
    with pytest.raises(RuntimeError, match="gk"):
        gam.check_forecast_range(frame=frame.head(1).with_columns(gk=float("nan")), name="test")


def test_run_fold_resumes_from_a_saved_fold(monkeypatch, tmp_path):
    fold = gam.GbFold(origin=GB_793.headline, month="2025-04", weather="ens")
    saved = pl.DataFrame({"g": [30_000.0]})
    saved.write_parquet(tmp_path / f"{fold.name}.parquet")
    monkeypatch.setattr(gam, "gb_features", lambda **_: pytest.fail("refitted a saved fold"))
    assert gam.run_fold(tables=tmp_path, fold=fold, out_dir=tmp_path).equals(saved)


def test_the_solar_floor_zeroes_a_near_degenerate_night_hour():
    terms = ("daytype_dls", "load1w", "f7")
    rng = np.random.default_rng(seed=3)
    training = _night_rows(n=400, solar=0.0).with_columns(
        solar=pl.Series(np.where(rng.random(400) < 0.1, rng.uniform(0.0, 0.05, 400), 0.0)),
        solar_capacity_mw=pl.lit(GB_793.solar_capacity_scale_mw),
    )
    tests = _night_rows(n=3, solar=0.0).with_columns(
        solar=pl.Series([0.0, 0.236, 3.0]),
        solar_capacity_mw=pl.lit(GB_793.solar_capacity_scale_mw),
    )
    floored_training = gam.floor_solar(rows=training)
    assert floored_training["solar"].max() == 0.0
    floored = gam.floor_solar(rows=tests)
    assert floored["solar"].to_list() == [0.0, 0.0, 3.0]
    assert floored["solar_floored"].to_list() == [False, True, False]
    assert gam.flag_counts(rows=floored, flag="solar_floored") == {23: 1}
    model = gam.fit_hour(hour=23, rows=floored_training, day_types=8, terms=terms)
    held = gam.clamp_solar(training=floored_training, rows=floored)
    forecast = gam.effect_matrix(model=model, rows=held).sum(axis=1)
    at_zero = gam.effect_matrix(model=model, rows=tests.with_columns(solar=0.0)).sum(axis=1)
    np.testing.assert_array_equal(forecast, at_zero)


def test_the_solar_floor_converts_solar_back_to_radiation_with_the_capacity():
    capacity = 20_000.0
    per_w_m2 = capacity / GB_793.solar_capacity_scale_mw
    rows = pl.DataFrame(
        {
            "local_hour": [6, 6, 6],
            "solar": [0.0, 0.9 * per_w_m2, 1.1 * per_w_m2],
            "solar_capacity_mw": [capacity] * 3,
        }
    )
    floored = gam.floor_solar(rows=rows)
    assert floored["solar"].to_list() == [0.0, 0.0, 1.1 * per_w_m2]
    assert floored["solar_floored"].to_list() == [False, True, False]


def test_run_fold_floors_training_and_test_rows_before_the_clamp(monkeypatch, tmp_path):
    fold = gam.GbFold(origin=GB_793.headline, month="2025-04", weather="ens")
    train_days = [date(2025, 3, 1) + timedelta(days=k) for k in range(10)]
    measured = _fold_rows(days=train_days, solar=[1.0, 5.0, 9.0], night=[0.3, 0.5])
    tests = _fold_rows(days=[date(2025, 4, 1)], solar=[4.0], night=[0.8])
    monkeypatch.setattr(gam, "gb_features", lambda **_: measured)
    monkeypatch.setattr(gam, "forecast_rows", lambda **_: tests)
    monkeypatch.setattr(gam, "check_weather_fill", lambda **_: 0)
    monkeypatch.setattr(gam, "target_cutoff", lambda **_: datetime(2025, 3, 20))
    captured = {}

    def fake_fit(**kwargs: object) -> Never:
        captured.update(kwargs)
        raise _StopAtFit

    monkeypatch.setattr(gam, "fit_and_filter", fake_fit)
    with pytest.raises(_StopAtFit):
        gam.run_fold(tables=tmp_path, fold=fold, out_dir=tmp_path)
    training = captured["training"]
    assert training.filter(pl.col("local_hour") == 3)["solar"].unique().to_list() == [0.0]
    assert training.filter(pl.col("local_hour") == 12)["solar"].min() == 1.0
    night = captured["tests"].filter(pl.col("local_hour") == 3)
    assert night["solar_floored"].to_list() == [True]
    assert night["solar"].to_list() == [0.0]
    day = captured["tests"].filter(pl.col("local_hour") == 12)
    assert day["solar"].to_list() == [4.0]


def test_the_hourly_gap_guard_refuses_a_gam_hidden_by_the_filter():
    frame = pl.DataFrame(
        {"local_hour": [0, 0, 12], "g": [40_000.0, 41_000.0, 30_000.0], "gk": [30_000.0] * 3}
    )
    with pytest.raises(RuntimeError, match="mean"):
        gam.check_hourly_gap(frame=frame, name="test")
    gam.check_hourly_gap(frame=frame.with_columns(g=pl.col("gk") + 4_000.0), name="test")


def _fake_fit_result(*, g_offset_at_hour_3: float) -> Callable[..., object]:
    """A fake `fit_and_filter` returning forecasts with every column `run_fold` selects."""

    def fake(**kwargs: object) -> object:
        tests = kwargs["tests"]
        assert isinstance(tests, pl.DataFrame)
        rows = tests.with_columns(
            **{column: pl.lit(None, dtype=pl.Datetime("us")) for column in gam.PROVENANCE},
            known_by=pl.col("time"),
            temp=pl.lit(10.0),
            g=30_000.0 + pl.when(pl.col("local_hour") == 3).then(g_offset_at_hour_3).otherwise(0),
            gk=pl.lit(30_000.0),
            states_used=pl.lit(1),
            filter_row_end=pl.col("time"),
            filter_features_end=pl.col("time"),
            train_features_end=pl.col("time"),
        ).with_columns(
            ens_fallback=pl.lit(False),
            load1d_fallback=pl.lit(False),
            load1w_fallback=pl.lit(False),
        )
        return gam.FitResult(rows=rows, hours={}, evaluations=0)

    return fake


@pytest.mark.parametrize(("offset", "written"), [(0.0, True), (9_000.0, False)])
def test_run_fold_guards_the_forecasts_before_writing_them(monkeypatch, tmp_path, offset, written):
    fold = gam.GbFold(origin=GB_793.headline, month="2025-04", weather="era5")
    train_days = [date(2025, 3, 1) + timedelta(days=k) for k in range(10)]
    monkeypatch.setattr(gam, "gb_features", lambda **_: _fold_rows(days=train_days, solar=[5.0]))
    monkeypatch.setattr(
        gam, "forecast_rows", lambda **_: _fold_rows(days=[date(2025, 4, 1)], solar=[5.0])
    )
    monkeypatch.setattr(gam, "check_weather_fill", lambda **_: 0)
    monkeypatch.setattr(gam, "target_cutoff", lambda **_: datetime(2025, 3, 20))
    monkeypatch.setattr(gam, "fit_and_filter", _fake_fit_result(g_offset_at_hour_3=offset))
    path = tmp_path / f"{fold.name}.parquet"
    if written:
        frame = gam.run_fold(tables=tmp_path, fold=fold, out_dir=tmp_path)
        assert pl.read_parquet(path).equals(frame)
    else:
        with pytest.raises(RuntimeError, match="mean"):
            gam.run_fold(tables=tmp_path, fold=fold, out_dir=tmp_path)
        assert not path.exists()
