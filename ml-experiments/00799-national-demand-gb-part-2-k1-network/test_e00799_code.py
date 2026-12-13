# ruff: noqa: DTZ001, E402 - the tables hold naive UTC times; sys.path is set first
"""Tests of experiment 799's settings, row builder, layouts, `K1-L`, and futility gate.

The tests build small synthetic frames and read no data file. Tests that need `torch` skip where
it is missing, as in CI.
"""

import ast
import importlib
import json
import math
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00799_paths import add_to_sys_path

add_to_sys_path()

import e00799_gate
from e00778_tables import history_column_names
from e00799_gate import (
    GateError,
    chain_finished,
    code_fingerprint,
    foreign_chains,
    output_root,
    require_markers,
    script_hashes,
)
from e00799_launch import (
    LOOKAHEAD_REPORTS,
    SINGLE_THREAD_ENVIRONMENT,
    gpu_is_busy,
    refuse_phase,
)
from e00799_score import (
    CONTRASTS,
    MIN_LEVEL_VALUES,
    QUANTILE_COLUMNS,
    assert_consecutive_months,
    audit_trigger,
    december_2022_forecasts,
    futility_gate,
    level_following,
    require_joined_rows,
    score_controls,
    slice_masks,
    slice_table,
    verdict,
)
from e00799_settings import (
    ARMS,
    CONTRAST_LEVEL,
    CONTROL_ARMS,
    DAY_OF_YEAR_COLUMNS,
    DECEMBER_2022,
    EMBEDDED_FORECAST_COLUMNS,
    GB,
    GB_799,
    LEVEL_GAP_DAYS,
    LEVEL_WINDOW_DAYS,
    ORIGINS,
    SEALED_FROM_MONTH,
    STAGES,
    STEP_ENS,
    STEP_FINETUNE,
    UPPER_AIR_COLUMNS,
    fold_first_day,
    plan_jobs,
    training_cutoff,
)
from e00799_world import (
    AGV_PUBLICATION_DELAY_DAYS,
    OriginError,
    add_day_lag,
    add_week_lag,
    apply_training_targets,
    assert_known_at_origin,
    assert_targets_known_at_cutoff,
    capacity_as_of,
    day_lag_minimum,
    embedded_forecasts_as_of,
    expected_table,
    fit_standardiser,
    knot_count,
    layout_for,
    regional_vintages,
    rewrite_with_lag_weather_init,
    scan_ens,
    select_rows,
    source_dir,
    training_cutoff_time,
)

CODE_DIR = Path(__file__).resolve().parent
ORIGIN = ORIGINS[0]
TARGET_DAY = date(2025, 1, 10)


# --- Imports -------------------------------------------------------------------------------------


def _imported_names(path: Path) -> list[tuple[str, str]]:
    """Return every (module, attribute) a script takes from another module, by `from` or alias."""
    tree = ast.parse(path.read_text())
    pairs: list[tuple[str, str]] = []
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            pairs += [(node.module, alias.name) for alias in node.names]
        elif isinstance(node, ast.Import):
            for alias in node.names:
                aliases[alias.asname or alias.name] = alias.name
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in aliases
            and aliases[node.value.id].startswith("e00")
        ):
            pairs.append((aliases[node.value.id], node.attr))
    return pairs


def test_every_attribute_taken_from_an_imported_module_exists() -> None:
    """Every `from module import name` and every `alias.name` of an experiment module resolves."""
    try:
        importlib.import_module("torch")
        has_torch = True
    except ModuleNotFoundError:
        has_torch = False
    checked = 0
    for path in sorted(CODE_DIR.glob("e00799_*.py")):
        for module_name, attribute in _imported_names(path):
            try:
                module = importlib.import_module(module_name)
            except ModuleNotFoundError as error:
                if not has_torch and error.name == "torch":
                    continue
                raise
            assert hasattr(module, attribute), f"{path.name}: {module_name}.{attribute} is missing"
            checked += 1
    assert checked > 50


# --- Folds, cutoffs, and jobs --------------------------------------------------------------------


def test_the_development_months_run_from_january_2023_to_may_2026() -> None:
    """There are 41 folds, none of them sealed."""
    months = GB.dev_months
    assert len(months) == 41
    assert months[0] == "2023-01"
    assert months[-1] == "2026-05"
    assert all(month < SEALED_FROM_MONTH for month in months)


def test_a_fold_trains_on_targets_up_to_three_days_before_its_first_day() -> None:
    """The cutoff is 00:00 UTC three days before the fold's first day, across a year end."""
    assert fold_first_day(month="2023-01") == date(2023, 1, 1)
    assert training_cutoff(month="2023-01") == date(2022, 12, 29)
    assert training_cutoff_time(month="2025-03") == datetime(2025, 2, 26)


def test_each_stage_plans_the_chains_of_the_plan() -> None:
    """Stage A has 48 chains, stage B 225, and stage E 33."""
    counts = {phase: len(plan_jobs(settings=GB_799, phase=phase)) for phase in ("A", "B", "E")}
    assert counts == {"A": 48, "B": 225, "E": 33}
    stage_b = plan_jobs(settings=GB_799, phase="B")
    assert {job.month for job in stage_b if job.arm == "k1"} >= {DECEMBER_2022}
    assert not {job.month for job in stage_b} & set(GB.screen_months)


def test_the_first_step_is_capped_at_100_epochs() -> None:
    """The ENS step runs up to 100 epochs, and the fine-tune step keeps its own cap."""
    assert STEP_ENS.max_epochs == 100
    assert STEP_FINETUNE.half_life_days == 90.0


def test_the_knot_count_grows_by_one_per_month() -> None:
    """The knot count of a fold is one more than that of the month before."""
    assert (
        knot_count(settings=GB_799, month="2025-02")
        == knot_count(settings=GB_799, month="2025-01") + 1
    )


# --- Layouts -------------------------------------------------------------------------------------


def _layout(name: str):  # noqa: ANN202 - the layout type is internal to the world module
    """Return the layout of one arm at the first step."""
    return layout_for(settings=GB_799, arm=GB_799.arm(name=name), step=STEP_ENS)


def test_k1_reads_the_upper_air_columns_the_day_of_year_and_the_history() -> None:
    """K1 keeps every column that a control removes."""
    layout = _layout("k1")
    assert set(UPPER_AIR_COLUMNS) & set(layout.weather + layout.mixer)
    assert set(DAY_OF_YEAR_COLUMNS) <= set(layout.datetime)
    assert layout.history
    assert "wind_times_capacity" in layout.weather
    assert "wind_capacity_gw" in layout.datetime


def test_each_control_changes_the_layout_in_the_planned_way() -> None:
    """A control removes or adds exactly the columns its label names."""
    base = _layout("k1")
    assert not set(DAY_OF_YEAR_COLUMNS) & set(_layout("no-doy").datetime)
    assert not set(UPPER_AIR_COLUMNS) & {*_layout("no-925hpa").weather, *_layout("no-925hpa").mixer}
    assert _layout("no-history").history == ()
    capacity = _layout("no-capacity")
    assert "wind_capacity_gw" not in capacity.datetime
    assert "wind_times_capacity" not in capacity.weather
    extra = _layout("neso-embedded")
    assert set(EMBEDDED_FORECAST_COLUMNS) <= set(extra.weather)
    assert len(extra.weather) == len(base.weather) + len(EMBEDDED_FORECAST_COLUMNS)
    assert _layout("live-gsp-lags") == base


def test_every_arm_has_a_layout_without_repeated_columns() -> None:
    """No column appears twice in one arm's layout."""
    for arm in ARMS:
        layout = _layout(arm.name)
        names = [*layout.weather, *layout.history, *layout.datetime, *layout.mixer]
        assert len(names) == len(set(names)), arm.name


# --- Lags and training targets -------------------------------------------------------------------


def _vintages(rows: list[tuple[str, datetime, datetime, float]]) -> pl.DataFrame:
    """Return a vintages frame from (series, hour, published, value) tuples."""
    return pl.DataFrame(
        {
            "series_id": [row[0] for row in rows],
            "time": [row[1] for row in rows],
            "published_at": [row[2] for row in rows],
            "cdca_run_number": [0] * len(rows),
            "settlement_run": ["R3"] * len(rows),
            "value_mw": [row[3] for row in rows],
        },
        schema_overrides={"cdca_run_number": pl.Int16},
    )


def test_the_day_lag_minimum_is_safe_at_a_cutoff_in_mid_day() -> None:
    """The lag's hour ends by a cutoff that does not fall on midnight, even off the hour."""
    cutoff = datetime(2025, 1, 9, 6, 30)
    times = [datetime(2025, 1, 10, 0) + timedelta(hours=hour) for hour in range(24)]
    frame = pl.DataFrame({"time": times, "cutoff": [cutoff] * 24}).with_columns(
        k=day_lag_minimum(time=pl.col("time"), cutoff=pl.col("cutoff"))
    )
    for row in frame.iter_rows(named=True):
        lag_end = row["time"] - timedelta(days=row["k"]) + timedelta(hours=1)
        assert lag_end <= cutoff
        earlier_end = lag_end + timedelta(days=1)
        assert row["k"] == 1 or earlier_end > cutoff


def test_the_day_lag_reads_the_newest_run_published_by_the_origin() -> None:
    """A run published after the origin is not read; the older run is."""
    origin = datetime(2025, 1, 9, 9)
    vintages = _vintages(
        [
            ("_A", datetime(2025, 1, 9, 5), datetime(2025, 1, 9, 8), 100.0),
            ("_A", datetime(2025, 1, 9, 5), datetime(2025, 1, 9, 10), 999.0),
        ]
    )
    frame = pl.DataFrame(
        {
            "series_id": ["_A"],
            "time": [datetime(2025, 1, 10, 5)],
            "origin_time": [origin],
            "measured_cutoff": [origin - timedelta(hours=1)],
        }
    )
    row = add_day_lag(frame=frame, vintages=vintages).row(0, named=True)
    assert row["day_lag_mw"] == 100.0
    assert row["day_lag_published_at"] <= origin
    live = add_day_lag(frame=frame, vintages=vintages, source="live").row(0, named=True)
    assert live["day_lag_mw_live"] == 999.0


def test_the_week_lag_falls_back_to_fourteen_days_where_seven_is_missing() -> None:
    """The fallback flag is set only where the 14-day value was read."""
    origin = datetime(2025, 1, 9, 9)
    vintages = _vintages(
        [("_A", datetime(2024, 12, 27, 12), datetime(2024, 12, 30), 50.0)],
    )
    frame = pl.DataFrame(
        {
            "series_id": ["_A"],
            "time": [datetime(2025, 1, 10, 12)],
            "local_date": [date(2025, 1, 10)],
            "local_hour": pl.Series([12], dtype=pl.Int8),
            "origin_time": [origin],
        }
    )
    row = add_week_lag(frame=frame, vintages=vintages).row(0, named=True)
    assert row["week_lag_mw"] == 50.0
    assert row["week_lag_fallback"] is True


def test_training_targets_are_the_values_published_by_the_cutoff() -> None:
    """A revision published after the cutoff does not replace the earlier value."""
    hour = datetime(2025, 1, 1, 6)
    vintages = _vintages(
        [
            ("_A", hour, datetime(2025, 1, 3), 10.0),
            ("_A", hour, datetime(2025, 1, 20), 11.0),
        ]
    )
    frame = pl.DataFrame({"series_id": ["_A"], "time": [hour], "target_mw": [12.0]})
    cutoff = datetime(2025, 1, 10)
    result = apply_training_targets(frame=frame, vintages=vintages, cutoff=cutoff)
    assert result["target_mw"].to_list() == [10.0]
    assert_targets_known_at_cutoff(frame=result, cutoff=cutoff)
    late = result.with_columns(target_published_at=pl.lit(datetime(2025, 1, 20)))
    with pytest.raises(OriginError):
        assert_targets_known_at_cutoff(frame=late, cutoff=cutoff)


def test_a_training_row_that_ends_after_the_cutoff_is_not_selected() -> None:
    """The fine-tune step drops every hour that ends after the fold's cutoff."""
    layout = _layout("k1")
    month = "2025-03"
    cutoff = training_cutoff_time(month=month)
    days = [date(2025, 2, 1) + timedelta(days=offset) for offset in range(26)]
    times = [
        datetime.combine(day, datetime.min.time()) + timedelta(hours=hour)
        for day in days
        for hour in range(24)
    ]
    frame = pl.DataFrame(
        {"time": times, "local_date": [t.date() for t in times], "target_mw": [1.0] * len(times)}
    ).with_columns(**{column: pl.lit(0.0) for column in layout.features})
    train, held = select_rows(
        settings=GB_799, frame=frame, step=STEP_FINETUNE, month=month, layout=layout
    )
    kept = pl.concat([train, held])
    assert kept.height
    assert kept["time"].max() + timedelta(hours=1) <= cutoff


# --- The look-ahead rules ------------------------------------------------------------------------


def _origin_row() -> dict[str, object]:
    """Return one valid row of the 09:00 UTC origin."""
    day = TARGET_DAY
    origin = datetime.combine(day - timedelta(days=1), datetime.min.time()) + timedelta(hours=9)
    run = datetime.combine(day - timedelta(days=1), datetime.min.time())
    history_first = history_column_names(settings=GB)[0]
    return {
        "series_id": "_A",
        "time": datetime.combine(day, datetime.min.time()) + timedelta(hours=6),
        "local_date": day,
        "origin_time": origin,
        "measured_cutoff": origin - timedelta(hours=GB.measured_lag_hours),
        "ens_init_time": run,
        "ens_available_at": run + timedelta(hours=GB.ens_publication_delay_hours),
        "ens_lead_hours": 30,
        "history_newest_init": run,
        history_first: 1.0,
        "solar_capacity_issue_time": origin - timedelta(days=3),
        "wind_capacity_issue_time": origin - timedelta(days=3),
        "wind_capacity_gw": 10.0,
        "embedded_issue_time": origin - timedelta(hours=3),
        "embedded_solar_forecast_gw": 1.0,
        "day_lag_time": datetime.combine(day, datetime.min.time()) + timedelta(hours=6, days=-1),
        "week_lag_time": datetime.combine(day, datetime.min.time()) + timedelta(hours=6, days=-7),
        **{
            f"{kind}_lag_{name}": value
            for kind in ("day", "week")
            for name, value in (
                ("mw", 5.0),
                ("end", origin - timedelta(hours=2)),
                ("published_at", origin - timedelta(hours=4)),
                ("weather_init", run - timedelta(days=1)),
            )
        },
    }


def _frame(row: dict[str, object]) -> pl.DataFrame:
    """Return a one-row frame of a row dict."""
    return pl.DataFrame([row], infer_schema_length=None)


def test_a_valid_row_passes_the_look_ahead_rules() -> None:
    """The reference row raises nothing."""
    assert_known_at_origin(settings=GB_799, origin=ORIGIN, frame=_frame(_origin_row()))


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("ens_init_time", datetime(2025, 1, 10)),
        ("ens_available_at", datetime(2025, 1, 9, 10)),
        ("ens_available_at", None),
        ("history_newest_init", datetime(2025, 1, 10)),
        ("history_newest_init", None),
        ("solar_capacity_issue_time", datetime(2025, 1, 9, 10)),
        ("wind_capacity_issue_time", datetime(2025, 1, 9, 10)),
        ("wind_capacity_issue_time", None),
        ("embedded_issue_time", datetime(2025, 1, 9, 9, 30)),
        ("embedded_issue_time", None),
        ("day_lag_end", datetime(2025, 1, 9, 9)),
        ("day_lag_end", None),
        ("day_lag_published_at", datetime(2025, 1, 9, 10)),
        ("day_lag_published_at", None),
        ("week_lag_end", datetime(2025, 1, 9, 9)),
        ("week_lag_published_at", datetime(2025, 1, 9, 12)),
        ("week_lag_weather_init", datetime(2025, 1, 9, 1)),
        ("measured_cutoff", datetime(2025, 1, 9, 7)),
        ("time", datetime(2025, 1, 9, 8)),
    ],
)
def test_a_row_read_after_the_origin_or_with_a_null_provenance_fails(
    column: str, value: datetime | None
) -> None:
    """Each corruption of the valid row raises `OriginError`."""
    row = _origin_row() | {column: value}
    if column == "time":
        row["ens_lead_hours"] = 24
    with pytest.raises(OriginError):
        assert_known_at_origin(settings=GB_799, origin=ORIGIN, frame=_frame(row))


# --- K1-L ----------------------------------------------------------------------------------------


def _forecast_frame(*, first: date, days: int, error_of_day) -> pl.DataFrame:  # noqa: ANN001
    """Return hourly K1 forecasts whose error on each day is `error_of_day(day_index)`."""
    rows = []
    for index in range(days):
        day = first + timedelta(days=index)
        for hour in range(24):
            time = datetime.combine(day, datetime.min.time()) + timedelta(hours=hour)
            actual = 20000.0
            median = actual + error_of_day(day)
            rows.append(
                {
                    "time": time,
                    "local_date": day,
                    "target_mw": actual,
                    **dict.fromkeys(QUANTILE_COLUMNS, median),
                }
            )
    return pl.DataFrame(rows)


def test_k1_l_subtracts_the_mean_error_of_the_28_days_ending_two_days_before() -> None:
    """The bias of a target day is the mean error of days D-2 to D-29 from any fold."""
    anchor = date(2025, 1, 1)

    def error(day: date) -> float:
        return float((day - anchor).days)

    previous = _forecast_frame(first=date(2024, 12, 1), days=31, error_of_day=error)
    current = _forecast_frame(first=date(2025, 1, 1), days=10, error_of_day=error)
    result = level_following(current=current, previous=previous)
    target_day = date(2025, 1, 6)
    window = [
        target_day - timedelta(days=LEVEL_GAP_DAYS + step) for step in range(LEVEL_WINDOW_DAYS)
    ]
    bias = sum(error(day) for day in window) / len(window)
    row = result.filter(pl.col("local_date") == target_day).row(0, named=True)
    assert row["q50"] == pytest.approx(20000.0 + error(target_day) - bias)
    assert row["q01"] == pytest.approx(row["q50"])
    assert result.height == current.height


def test_k1_l_keeps_the_forecast_where_the_window_is_short() -> None:
    """With fewer than 14 days of errors the forecast is unchanged."""
    current = _forecast_frame(first=date(2025, 1, 1), days=10, error_of_day=lambda _day: 100.0)
    result = level_following(current=current, previous=None)
    assert MIN_LEVEL_VALUES > 1
    assert result["q50"].to_list() == current["q50"].to_list()


def test_k1_l_does_not_read_an_error_from_the_target_day_or_the_day_before() -> None:
    """A large error on the two days before the target day leaves its forecast unchanged."""
    anchor = date(2025, 1, 20)

    def error(day: date) -> float:
        return 5000.0 if day >= anchor - timedelta(days=1) else 0.0

    previous = _forecast_frame(first=date(2024, 12, 1), days=31, error_of_day=error)
    current = _forecast_frame(first=date(2025, 1, 1), days=31, error_of_day=error)
    result = level_following(current=current, previous=previous).filter(
        pl.col("local_date") == anchor
    )
    assert result["q50"].to_list() == [20000.0 + 5000.0] * 24


# --- The futility gate and the verdict -----------------------------------------------------------


def test_the_futility_gate_advances_on_a_better_network_and_few_failures() -> None:
    """K1 at GK's level with 2 failed chains in 48 advances."""
    result = futility_gate(k1_mae_mw=986.0, gk_mae_mw=986.0, failed_chains=2, total_chains=48)
    assert result.advance
    assert not result.reasons


def test_the_futility_gate_stops_a_network_worse_than_gk() -> None:
    """K1 above GK's mean MAE stops the part."""
    result = futility_gate(k1_mae_mw=987.0, gk_mae_mw=986.0, failed_chains=0, total_chains=48)
    assert not result.advance
    assert "exceeds GK" in result.reasons[0]


def test_the_futility_gate_stops_at_more_than_five_percent_failed_chains() -> None:
    """Three failed chains in 48 (6.25%) stop the part; two (4.2%) do not."""
    assert not futility_gate(
        k1_mae_mw=900.0, gk_mae_mw=986.0, failed_chains=3, total_chains=48
    ).advance
    assert futility_gate(k1_mae_mw=900.0, gk_mae_mw=986.0, failed_chains=2, total_chains=48).advance


def test_the_audit_trigger_fires_beyond_five_percent_either_way() -> None:
    """A control that moves either MAE by more than 5% triggers an audit."""
    assert not audit_trigger(change=0.04, regional_change=-0.04)
    assert audit_trigger(change=-0.06, regional_change=0.0)
    assert audit_trigger(change=0.0, regional_change=0.051)


def _interval(*, lower: float, upper: float) -> dict[str, float]:
    """Return a contrast result with the same bounds for both interval kinds."""
    return {
        "bootstrap_lower": lower,
        "bootstrap_upper": upper,
        "t_lower": lower,
        "t_upper": upper,
    }


def test_the_verdict_follows_the_pre_registered_rule() -> None:
    """Supported, small gain, refuted, and inconclusive each arise from their bounds."""
    assert (
        verdict(c1=_interval(lower=-9, upper=-1), plain=_interval(lower=-9, upper=-2))
        == "supported"
    )
    assert (
        verdict(c1=_interval(lower=-5, upper=2), plain=_interval(lower=-9, upper=-2))
        == "small gain"
    )
    assert verdict(c1=_interval(lower=1, upper=9), plain=_interval(lower=1, upper=9)) == "refuted"
    assert (
        verdict(c1=_interval(lower=-5, upper=2), plain=_interval(lower=-3, upper=2))
        == "inconclusive"
    )


def test_the_seven_contrasts_are_named_c1_to_c7() -> None:
    """The contrasts are C1 to C7, and the pre-trained ones wait for their chains."""
    assert [contrast.name for contrast in CONTRASTS] == [f"C{i}" for i in range(1, 8)]
    assert {c.name for c in CONTRASTS if c.needs} == {"C5", "C7"}


def test_a_lag_read_with_a_null_weather_run_fails_the_look_ahead_rules() -> None:
    """A lag whose own hour is inside the rows but has no ENS run is a violation, not a pass."""
    row = _origin_row()
    row["day_lag_time"] = row["time"]
    row["day_lag_weather_init"] = None
    frame = _frame(row).with_columns(pl.col("day_lag_weather_init").cast(pl.Datetime("us")))
    with pytest.raises(OriginError):
        assert_known_at_origin(settings=GB_799, origin=ORIGIN, frame=frame)


# --- The build step on the real tables' shapes ---------------------------------------------------


def test_the_embedded_forecast_reads_the_newest_issue_by_the_origin_with_both_half_hours(
    tmp_path: Path,
) -> None:
    """An issue after the origin, and an issue covering one half-hour only, are not chosen."""
    columns = (
        "SETTLEMENT_DATE",
        "SETTLEMENT_PERIOD",
        "Forecast_Datetime",
        "EMBEDDED_SOLAR_FORECAST",
        "EMBEDDED_WIND_FORECAST",
    )
    day = "2025-01-10T00:00:00"
    records = [
        (day, "1", "2025-01-09T06:00:00Z", "1", "10"),
        (day, "2", "2025-01-09T06:00:00Z", "3", "10"),
        (day, "1", "2025-01-09T08:00:00Z", "50", "10"),
        (day, "1", "2025-01-09T12:00:00Z", "100", "10"),
        (day, "2", "2025-01-09T12:00:00Z", "100", "10"),
    ]
    path = tmp_path / "embedded.parquet"
    pl.DataFrame(records, schema=list(columns), orient="row").write_parquet(path)
    result = embedded_forecasts_as_of(
        path=path, origin=ORIGIN, first_day=date(2025, 1, 10), last_day=date(2025, 1, 10)
    )
    assert result.height == 1
    row = result.row(0, named=True)
    assert row["time"] == datetime(2025, 1, 10, 0)
    assert row["embedded_solar_forecast_mw"] == pytest.approx(2.0)
    assert row["embedded_issue_time"] == datetime(2025, 1, 9, 6)


def test_wind_capacity_is_the_newest_issue_at_or_before_the_origin() -> None:
    """An issue after the origin is never read, and a day before the first issue gets null."""
    issues = pl.DataFrame(
        {
            "issue_time": [datetime(2025, 1, 5), datetime(2025, 1, 9, 12)],
            "solar_capacity_mw": [1.0, 2.0],
            "wind_capacity_mw": [100.0, 999.0],
        }
    )
    origins = pl.DataFrame(
        {
            "local_date": [date(2025, 1, 1), date(2025, 1, 10)],
            "origin_time": [datetime(2024, 12, 31, 9), datetime(2025, 1, 9, 9)],
        }
    )
    result = capacity_as_of(issues=issues, origins=origins)
    assert result["wind_capacity_mw"].to_list() == [None, 100.0]


def test_the_hourly_ens_files_scan_with_the_union_of_their_schemas(tmp_path: Path) -> None:
    """A file without a column reads null there, and a NaN reads as null."""
    old = tmp_path / "20240101T00.parquet"
    new = tmp_path / "20250101T00.parquet"
    pl.DataFrame({"init_time": [1], "value": [float("nan")]}).write_parquet(old)
    pl.DataFrame({"init_time": [2], "value": [3.0], "missing_tcc": [True]}).write_parquet(new)
    result = scan_ens(paths=[new, old]).sort("init_time").collect()
    assert result["value"].to_list() == [None, 3.0]
    assert result["missing_tcc"].to_list() == [None, True]


def test_the_lag_weather_run_of_a_lag_in_the_previous_year_is_found(tmp_path: Path) -> None:
    """Joining the year files together gives a lag across the year end its weather run."""
    run = datetime(2024, 12, 30)
    rows = {
        2024: pl.DataFrame(
            {
                "series_id": ["GB"],
                "time": [datetime(2024, 12, 31, 6)],
                "local_date": [date(2024, 12, 31)],
                "ens_init_time": [run],
                "day_lag_time": [datetime(2024, 12, 30, 6)],
                "week_lag_time": [None],
            },
            schema_overrides={"week_lag_time": pl.Datetime("us")},
        ),
        2025: pl.DataFrame(
            {
                "series_id": ["GB"],
                "time": [datetime(2025, 1, 1, 6)],
                "local_date": [date(2025, 1, 1)],
                "ens_init_time": [datetime(2024, 12, 31)],
                "day_lag_time": [datetime(2024, 12, 31, 6)],
                "week_lag_time": [None],
            },
            schema_overrides={"week_lag_time": pl.Datetime("us")},
        ),
    }
    paths = []
    for year, frame in rows.items():
        path = tmp_path / f"{year}.parquet"
        frame.write_parquet(path)
        paths.append(path)
    rewrite_with_lag_weather_init(paths=paths)
    assert pl.read_parquet(paths[1])["day_lag_weather_init"].to_list() == [run]
    rewrite_with_lag_weather_init(paths=paths)  # a second pass adds no `_right` columns
    assert "day_lag_weather_init_right" not in pl.read_parquet(paths[1]).columns


# --- Non-finite inputs ---------------------------------------------------------------------------


def test_the_standardiser_raises_on_a_nan_or_an_all_null_column() -> None:
    """A NaN is a value to Polars, so the fit must refuse it; an all-null column has no mean."""
    good = pl.DataFrame({"a": [1.0, 2.0, 3.0]})
    assert fit_standardiser(frame=good, columns=("a",))["a"][0] == pytest.approx(2.0)
    with pytest.raises(ValueError, match="NaN"):
        fit_standardiser(frame=good.with_columns(a=pl.Series([1.0, math.nan, 3.0])), columns=("a",))
    with pytest.raises(ValueError, match="non-finite"):
        fit_standardiser(
            frame=pl.DataFrame({"a": [None, None]}, schema={"a": pl.Float64}), columns=("a",)
        )


def _expected_rows(*, nan_in: str | None, null_share: float) -> tuple[pl.DataFrame, dict]:
    """Return one series' hourly rows over K1's expected columns, and a standardiser for them."""
    layout = _layout("k1")
    n_hours = 20
    times = [datetime(2025, 1, 1) + timedelta(hours=hour) for hour in range(n_hours)]
    frame = pl.DataFrame({"series_id": ["GB"] * n_hours, "time": times}).with_columns(
        **{column: pl.lit(0.0) for column in layout.expected}
    )
    if nan_in is not None:
        frame = frame.with_columns(
            pl.when(pl.col("time").dt.hour() == 3)
            .then(math.nan)
            .otherwise(pl.col(nan_in))
            .alias(nan_in)
        )
    if null_share:
        cut = int(n_hours * null_share)
        first = layout.expected[0]
        frame = frame.with_columns(
            pl.when(pl.col("time") < times[cut]).then(None).otherwise(pl.col(first)).alias(first)
        )
    return frame, dict.fromkeys(layout.expected, (0.0, 1.0))


def test_the_expected_table_refuses_a_nan_and_a_mostly_missing_column() -> None:
    """A NaN raises, as do rows of which fewer than 90% are complete; a complete table passes."""
    layout = _layout("k1")
    frame, standardiser = _expected_rows(nan_in=None, null_share=0.0)
    table, _ = expected_table(rows=frame, layout=layout, standardiser=standardiser, settings=GB_799)
    assert np.isfinite(table[0, :20].astype(np.float32)).all()
    frame, standardiser = _expected_rows(nan_in=layout.expected[0], null_share=0.0)
    with pytest.raises(ValueError, match="NaN"):
        expected_table(rows=frame, layout=layout, standardiser=standardiser, settings=GB_799)
    frame, standardiser = _expected_rows(nan_in=None, null_share=0.5)
    with pytest.raises(ValueError, match="every input finite"):
        expected_table(rows=frame, layout=layout, standardiser=standardiser, settings=GB_799)


def test_the_layout_leaves_out_total_cloud_cover() -> None:
    """Experiment 793's table lacks cloud cover for 27% of its rows, so no arm reads it."""
    for arm in ARMS:
        layout = _layout(arm.name)
        assert not [name for name in layout.features if "cloud" in name], arm.name


# --- Leakage rules that mutation testing found uncovered -----------------------------------------


def test_a_gsp_group_run_is_published_two_days_after_its_flow_run_date() -> None:
    """The publication delay is 2 days, at 00:00 UTC."""
    assert AGV_PUBLICATION_DELAY_DAYS == 2
    agv = pl.DataFrame(
        {
            "time": [datetime(2025, 1, 5, 6, 0), datetime(2025, 1, 5, 6, 30)] * 2,
            "gsp_group": ["_A"] * 4,
            "settlement_run": ["II"] * 4,
            "cdca_run_number": [1] * 4,
            "import_export": ["I", "I", "E", "E"],
            "take_mwh": [10.0, 10.0, 2.0, 2.0],
            "flow_run_date": [date(2025, 1, 6)] * 4,
        },
        schema_overrides={"cdca_run_number": pl.Int16},
    )
    result = regional_vintages(agv=agv, publication_delay_days=AGV_PUBLICATION_DELAY_DAYS)
    assert result["published_at"].to_list() == [datetime(2025, 1, 8)]


def test_a_gsp_group_day_lag_is_found_when_the_newest_run_is_ten_days_old() -> None:
    """The day lag search reaches back 10 days where nothing newer is published."""
    origin = datetime(2025, 1, 9, 9)
    vintages = _vintages([("_A", datetime(2024, 12, 31, 5), datetime(2025, 1, 7), 70.0)])
    frame = pl.DataFrame(
        {
            "series_id": ["_A"],
            "time": [datetime(2025, 1, 10, 5)],
            "origin_time": [origin],
            "measured_cutoff": [origin - timedelta(hours=1)],
        }
    )
    row = add_day_lag(frame=frame, vintages=vintages).row(0, named=True)
    assert row["day_lag_mw"] == 70.0
    assert row["day_lag_time"] == datetime(2024, 12, 31, 5)


def test_the_week_lag_is_the_same_local_hour_seven_local_days_back_across_a_clock_change() -> None:
    """On the first day of summer time, 12:00 local is 11:00 UTC and its lag is 12:00 UTC."""
    origin = datetime(2025, 3, 30, 9)
    vintages = _vintages(
        [
            ("_A", datetime(2025, 3, 24, 12), datetime(2025, 3, 26), 1.0),
            ("_A", datetime(2025, 3, 25, 12), datetime(2025, 3, 26), 2.0),
        ]
    )
    frame = pl.DataFrame(
        {
            "series_id": ["_A"],
            "time": [datetime(2025, 3, 31, 11)],
            "local_date": [date(2025, 3, 31)],
            "local_hour": pl.Series([12], dtype=pl.Int8),
            "origin_time": [origin],
        }
    )
    row = add_week_lag(frame=frame, vintages=vintages).row(0, named=True)
    assert row["week_lag_time"] == datetime(2025, 3, 24, 12)
    assert row["week_lag_mw"] == 1.0


def _daily_frame(*, layout, month: str) -> pl.DataFrame:  # noqa: ANN001
    """Return hourly rows from 1 February 2025 to 26 February 2025 for the month's fold."""
    days = [date(2025, 2, 1) + timedelta(days=offset) for offset in range(26)]
    times = [
        datetime.combine(day, datetime.min.time()) + timedelta(hours=hour)
        for day in days
        for hour in range(24)
    ]
    del month
    return pl.DataFrame(
        {"time": times, "local_date": [t.date() for t in times], "target_mw": [1.0] * len(times)}
    ).with_columns(**{column: pl.lit(0.0) for column in layout.features})


def test_the_first_step_drops_the_hours_that_end_after_the_cutoff() -> None:
    """With a 3-day embargo only the cutoff filter removes the cutoff day's hours."""
    layout = _layout("k1")
    month = "2025-03"
    cutoff = training_cutoff_time(month=month)
    frame = _daily_frame(layout=layout, month=month)
    train, held = select_rows(
        settings=GB_799, frame=frame, step=STEP_ENS, month=month, layout=layout
    )
    kept = pl.concat([train, held])
    assert kept["time"].max() + timedelta(hours=1) == cutoff
    assert frame["time"].max() + timedelta(hours=1) > cutoff


def test_the_fine_tune_step_embargoes_seven_days_and_halves_the_weight_for_the_next_seven() -> None:
    """Target days 0 to 6 days before the fold are dropped; days 7 to 13 carry half weight."""
    layout = _layout("k1")
    month = "2025-03"
    frame = _daily_frame(layout=layout, month=month)
    train, held = select_rows(
        settings=GB_799, frame=frame, step=STEP_FINETUNE, month=month, layout=layout
    )
    kept = pl.concat([train, held])
    assert kept["age_days"].min() == 7
    for age in (7, 13, 14, 20):
        weight = kept.filter(pl.col("age_days") == age)["weight"][0]
        decay = 0.5 ** (age / 90.0)
        expected = decay * (0.5 if age < 14 else 1.0)
        assert weight == pytest.approx(expected, rel=1e-5)


# --- Gate, fingerprints, and launcher refusals ---------------------------------------------------


def test_the_gate_refuses_an_edited_an_added_and_a_removed_script(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each marker records every script, so any change to the set of scripts refuses."""
    monkeypatch.setattr(e00799_gate, "experiment_dir", lambda *, settings: tmp_path)
    hashes = script_hashes()

    def write(scripts: dict[str, str]) -> None:
        (tmp_path / "review").mkdir(exist_ok=True)
        for marker in e00799_gate.MARKERS:
            (tmp_path / "review" / f"{marker}.json").write_text(json.dumps({"scripts": scripts}))

    write(hashes)
    require_markers(settings=GB_799)
    edited = dict(hashes)
    edited["e00799_world.py"] = "0" * 64
    removed = {name: digest for name, digest in hashes.items() if name != "e00799_score.py"}
    added = hashes | {"e00799_new.py": "1" * 64}
    for scripts in (edited, removed, added):
        write(scripts)
        with pytest.raises(GateError):
            require_markers(settings=GB_799)


def test_a_chain_finished_under_other_code_is_unfinished_and_foreign(tmp_path: Path) -> None:
    """`done.json` records the code fingerprint; another fingerprint reruns and is refused."""
    current = tmp_path / "chains" / "k1" / "2025-01" / "s0"
    other = tmp_path / "chains" / "k1" / "2025-01" / "s1"
    old = tmp_path / "chains" / "k1" / "2025-01" / "s2"
    for folder, record in (
        (current, {"fingerprint": code_fingerprint()}),
        (other, {"fingerprint": "f" * 64}),
        (old, {}),
    ):
        folder.mkdir(parents=True)
        (folder / "done.json").write_text(json.dumps(record))
    assert chain_finished(folder=current)
    assert not chain_finished(folder=other)
    assert not chain_finished(folder=old)
    assert not chain_finished(folder=tmp_path / "missing")
    assert set(foreign_chains(root=tmp_path)) == {
        "chains/k1/2025-01/s1",
        "chains/k1/2025-01/s2",
    }
    assert set(foreign_chains(root=tmp_path, accepted=frozenset({"f" * 64}))) == {
        "chains/k1/2025-01/s2"
    }


def test_stage_a_waits_for_clean_look_ahead_reports(tmp_path: Path) -> None:
    """Stage A is refused without the three reports, or with a violation, and runs with them."""
    assert refuse_phase(root=tmp_path, phase="A") is not None
    assert refuse_phase(root=tmp_path, phase="A", smoke=True) is None
    folder = tmp_path / "lookahead"
    folder.mkdir()
    for name in LOOKAHEAD_REPORTS:
        report = {"violation": None} if name == "training_targets" else {"violations": {}}
        (folder / f"{name}.json").write_text(json.dumps(report))
    assert refuse_phase(root=tmp_path, phase="A") is None
    (folder / "09utc.json").write_text(json.dumps({"violations": {"rule": 3}}))
    assert refuse_phase(root=tmp_path, phase="A") is not None


def test_the_first_chain_is_checked_against_the_plans_cost_per_chain() -> None:
    """Stages A, B, and E estimate 0.03 GPU-process-hours per chain."""
    per_chain = {stage.name: stage.estimate_gpu_hours_per_chain for stage in STAGES}
    assert per_chain["A"] == per_chain["B"] == per_chain["E"] == 0.03


def test_every_worker_pins_one_blas_thread() -> None:
    """The launcher sets the three BLAS environment variables of its workers to 1."""
    assert SINGLE_THREAD_ENVIRONMENT == {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }


def test_k1_l_needs_every_december_2022_chain_and_consecutive_months(tmp_path: Path) -> None:
    """A missing December 2022 chain raises, and a gap in the months raises."""
    with pytest.raises(FileNotFoundError):
        december_2022_forecasts(settings=GB_799, root=tmp_path)
    assert_consecutive_months(first_before="2022-12", months=["2023-01", "2023-02"])
    with pytest.raises(ValueError, match="consecutive"):
        assert_consecutive_months(first_before="2022-12", months=["2023-01", "2023-03"])
    with pytest.raises(ValueError, match="consecutive"):
        assert_consecutive_months(first_before="2022-12", months=["2023-02"])


def test_the_contrast_level_is_the_bonferroni_level_of_seven_contrasts() -> None:
    """Each contrast covers 99.29%."""
    assert CONTRAST_LEVEL == 99.29


def test_a_small_gain_needs_the_t_interval_below_zero_as_well() -> None:
    """A plain difference below zero by the bootstrap alone is inconclusive."""
    plain = _interval(lower=-9, upper=-2) | {"t_upper": 1.0}
    assert verdict(c1=_interval(lower=-5, upper=2), plain=plain) == "inconclusive"


def test_require_joined_rows_raises_on_an_empty_or_short_join() -> None:
    """A validation join must keep every expected row and at least one."""
    require_joined_rows(joined=5, expected=5, label="ok")
    with pytest.raises(RuntimeError):
        require_joined_rows(joined=0, expected=0, label="empty")
    with pytest.raises(RuntimeError):
        require_joined_rows(joined=4, expected=5, label="short")


def test_gpu_busy_check_allows_two_other_processes_and_refuses_three() -> None:
    """Two other processes are allowed, three are refused, and the refusal exits with code 7."""
    assert not gpu_is_busy(processes=[])
    assert not gpu_is_busy(processes=["1, python, 800 MiB", "2, python, 800 MiB"])
    assert gpu_is_busy(processes=["1, a, 1 MiB", "2, b, 1 MiB", "3, c, 1 MiB"])
    assert e00799_gate.EXIT_GPU_BUSY == 7


def test_the_controls_scorer_runs_end_to_end_on_the_stage_a_chains(tmp_path: Path) -> None:
    """`score_controls` (no benchmarks) scores the six controls against K1 on the screen months.

    The test reads the finished stage A chains of the private data folder through a symbolic link,
    writes into `tmp_path`, and skips where the chains do not exist (CI).
    """
    real = source_dir(settings=GB_799)
    chains = output_root(settings=GB_799, smoke=False) / "chains"
    if not chains.exists() or not (real / "benchmarks").exists():
        pytest.skip("the stage A chains are not in this data folder")
    (tmp_path / "chains").symlink_to(chains, target_is_directory=True)
    score_controls(settings=GB_799, root=tmp_path, source=real)
    controls = json.loads((tmp_path / "scores" / "controls.json").read_text())["controls"]
    assert set(CONTROL_ARMS) <= set(controls)
    for control in CONTROL_ARMS:
        result = controls[control]
        assert result["blocks"] > 0
        for key in ("treatment_mean", "reference_mean", "regional_mae_change_share"):
            assert math.isfinite(result[key]), (control, key)


def test_slice_table_returns_all_twelve_slices_with_the_right_row_counts() -> None:
    """Every slice of a two-system, one-year frame comes back with its hand-counted rows."""
    days = pl.date_range(date(2024, 1, 1), date(2024, 12, 31), interval="1d", eager=True)
    frame = (
        pl.DataFrame({"local_date": days})
        .join(pl.DataFrame({"local_hour": list(range(24))}), how="cross")
        .join(pl.DataFrame({"system": ["k1", "neso"]}), how="cross")
        .with_columns(
            time=pl.col("local_date").cast(pl.Datetime) + pl.duration(hours=pl.col("local_hour")),
            daily_temperature_c=(pl.col("local_date").dt.ordinal_day() % 40 - 4).cast(pl.Float64),
            public_holiday=(
                pl.col("local_date").is_in(
                    [date(2024, 1, 1), date(2024, 8, 26), date(2024, 12, 25)]
                )
            ),
            midday_ssrd_w_m2=(pl.col("local_date").dt.ordinal_day() % 7 * 50.0),
            origin=pl.lit("09utc"),
            seed=pl.lit(0),
            actual_mw=pl.lit(100.0),
            ae=pl.lit(1.0),
            ape=pl.lit(1.0),
            error=pl.lit(0.0),
        )
    )
    table = slice_table(losses=frame)
    rows = {
        name: int(frame.filter(mask.fill_null(value=False)).height)
        for name, mask in slice_masks(rows=frame).items()
    }
    counted = dict(table.group_by("slice").agg(pl.col("hours").sum()).iter_rows())
    assert len(counted) == 12
    assert counted == rows
    per_system = 2
    assert rows["all"] == 366 * 24 * per_system
    assert rows["winter"] == (31 + 29 + 31) * 24 * per_system
    assert rows["spring"] == (31 + 30 + 31) * 24 * per_system
    assert rows["summer"] == (30 + 31 + 31) * 24 * per_system
    assert rows["autumn"] == (30 + 31 + 30) * 24 * per_system
    assert rows["evening_peak"] == 366 * per_system
    assert rows["bank_holidays"] == 3 * 24 * per_system
    assert rows["christmas"] == 9 * 24 * per_system
    assert 0 < rows["coldest_tenth_of_days"] < rows["all"]
    assert 0 < rows["below_0c"] < rows["all"]
    assert 0 < rows["winter_weekdays"] < rows["winter"]
    assert 0 < rows["sunniest_tenth_of_summer_middays"] < rows["summer"]
