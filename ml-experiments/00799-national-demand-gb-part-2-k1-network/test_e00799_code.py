# ruff: noqa: DTZ001, E402 - the tables hold naive UTC times; sys.path is set first
"""Tests of experiment 799's settings, row builder, layouts, `K1-L`, and futility gate.

The tests build small synthetic frames and read no data file. Tests that need `torch` skip where
it is missing, as in CI.
"""

import ast
import importlib
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00799_paths import add_to_sys_path

add_to_sys_path()

from e00778_tables import history_column_names
from e00799_score import (
    CONTRASTS,
    MIN_LEVEL_VALUES,
    QUANTILE_COLUMNS,
    audit_trigger,
    futility_gate,
    level_following,
    verdict,
)
from e00799_settings import (
    ARMS,
    DAY_OF_YEAR_COLUMNS,
    DECEMBER_2022,
    EMBEDDED_FORECAST_COLUMNS,
    GB,
    GB_799,
    LEVEL_GAP_DAYS,
    LEVEL_WINDOW_DAYS,
    ORIGINS,
    SEALED_FROM_MONTH,
    STEP_ENS,
    STEP_FINETUNE,
    UPPER_AIR_COLUMNS,
    fold_first_day,
    plan_jobs,
    training_cutoff,
)
from e00799_world import (
    OriginError,
    add_day_lag,
    add_week_lag,
    apply_training_targets,
    assert_known_at_origin,
    assert_targets_known_at_cutoff,
    day_lag_minimum,
    knot_count,
    layout_for,
    select_rows,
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
