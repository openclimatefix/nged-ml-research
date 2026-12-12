"""Tests of experiment 793's look-ahead rules, input readers, and population weights.

Every test builds a small synthetic frame, so no test needs the private data folder.
"""

# ruff: noqa: D103, ANN001, ANN201, DTZ001 - names document tests; every time here is naive UTC
import ast
import importlib
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import h3
import numpy as np
import polars as pl
import pytest
import shapely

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
