# ruff: noqa: DTZ001, E402 - the tables hold naive UTC times; sys.path is set first
"""Tests of experiment 799's stage D1, K1-P: step 0, the calendar, the readers, and the scorer.

The tests build small synthetic frames and tables. A test that needs a private data file skips
where `DATA_PATH_INTERNAL` does not hold it, and a test that needs `torch` skips where it is
missing, as in CI.
"""

import json
import random
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00799_paths import add_to_sys_path

add_to_sys_path()

import e00799_d1_score
import e00799_d1_settings
import e00799_d1_step0
import e00799_d1_weather as weather_module
import e00799_gate
import e00799_launch
from e00778_gate import local_columns
from e00799_d1_calendar import (
    SCOTLAND_ONE_OFFS,
    bank_holidays,
    flag_table,
    with_public_holiday_flag,
)
from e00799_d1_score import (
    comparator_arm,
    control_check_rule,
    screen_gate,
)
from e00799_d1_settings import (
    D1_ARMS,
    D1_STAGES,
    EXIT_WEATHER_TABLES_ABSENT,
    GB_799_D1,
    NESO_SOLAR_COLUMN,
    NS_ARM,
    P_3MONTH_ARM,
    P_ARM,
    PLACEBO_ARM,
    PW_3MONTH_ARM,
    PW_ARM,
    RERUN_ARM,
    STEP0_ROWS,
    STEPS_PRETRAINED,
    D1Arm,
    held_loss_weighted,
    knot_freeze_index,
    plan_jobs_d1,
    recency_weight,
    step0_cutoff_date,
)
from e00799_d1_sources import CAPACITY_STEP_LIMIT, capacity_series
from e00799_d1_step0 import (
    REGIONAL_FIRST_DAY,
    Step0Rows,
    add_products,
    assemble_step0,
    assert_before_cutoff,
    mask_regional_targets,
    recency_weight_expr,
    rows_within_months,
    select_step0_rows,
    step0_layout,
    weight_share_within_months,
)
from e00799_d1_weather import (
    ENS_COLUMN_MAP,
    FIRST_DEMAND_DAY,
    USABLE_DAY,
    WEATHER_TIME,
    DonorYears,
    derange,
    donor_date,
    draw_donor_years,
    history_frame,
    read_hourly_weather,
    weather_columns,
)
from e00799_gate import EXIT_GATE, MARKERS, script_hashes
from e00799_settings import GB_799
from e00799_world import (
    CAPACITY_PRODUCT_COLUMNS,
    DATETIME_COLUMNS,
    LAG_BLOCK,
    OriginError,
    add_day_lag,
    assert_finite_or_null,
    ens_mean_columns,
    held_week,
    layout_for,
    select_rows,
)

CODE_DIR = Path(__file__).resolve().parent
SETTINGS = GB_799_D1
COUNTRY = SETTINGS.country
SERIES = list(COUNTRY.series_ids)
P = next(arm for arm in D1_ARMS if arm.name == P_ARM)
THREE_MONTH = next(arm for arm in D1_ARMS if arm.name == P_3MONTH_ARM)
GOV_UK_SCOTLAND = [
    "2021-01-01",
    "2021-01-04",
    "2021-04-02",
    "2021-05-03",
    "2021-05-31",
    "2021-08-02",
    "2021-11-30",
    "2021-12-27",
    "2021-12-28",
    "2022-01-03",
    "2022-01-04",
    "2022-04-15",
    "2022-05-02",
    "2022-06-02",
    "2022-06-03",
    "2022-08-01",
    "2022-09-19",
    "2022-11-30",
    "2022-12-26",
    "2022-12-27",
    "2023-01-02",
    "2023-01-03",
    "2023-04-07",
    "2023-05-01",
    "2023-05-08",
    "2023-05-29",
    "2023-08-07",
    "2023-11-30",
    "2023-12-25",
    "2023-12-26",
    "2024-01-01",
    "2024-01-02",
    "2024-03-29",
    "2024-05-06",
    "2024-05-27",
    "2024-08-05",
    "2024-12-02",
    "2024-12-25",
    "2024-12-26",
    "2025-01-01",
    "2025-01-02",
    "2025-04-18",
    "2025-05-05",
    "2025-05-26",
    "2025-08-04",
    "2025-12-01",
    "2025-12-25",
    "2025-12-26",
    "2026-01-01",
    "2026-01-02",
    "2026-04-03",
    "2026-05-04",
    "2026-05-25",
    "2026-06-15",
    "2026-08-03",
    "2026-11-30",
    "2026-12-25",
    "2026-12-28",
    "2027-01-01",
    "2027-01-04",
    "2027-03-26",
    "2027-05-03",
    "2027-05-31",
    "2027-08-02",
    "2027-11-30",
    "2027-12-27",
    "2027-12-28",
    "2028-01-03",
    "2028-01-04",
    "2028-04-14",
    "2028-05-01",
    "2028-05-29",
    "2028-08-07",
    "2028-11-30",
    "2028-12-25",
    "2028-12-26",
    "2029-01-01",
    "2029-01-02",
    "2029-03-30",
    "2029-05-07",
    "2029-05-28",
    "2029-08-06",
    "2029-11-30",
    "2029-12-25",
    "2029-12-26",
]
"""GOV.UK's Scotland bank holidays of 2021 to 2029, copied from its `bank-holidays.json`."""


def top(frame: pl.DataFrame, column: str) -> Any:
    """Return the largest value of a column (typed loosely, as Polars types a Series maximum)."""
    return frame.select(pl.col(column).max()).item()


def bottom(frame: pl.DataFrame, column: str) -> Any:
    """Return the smallest value of a column (typed loosely, as Polars types a Series minimum)."""
    return frame.select(pl.col(column).min()).item()


# --- The public-holiday flag --------------------------------------------------------------------


def test_every_year_of_step_0_has_at_least_8_england_and_wales_bank_holidays() -> None:
    """The rule gives 8 or more holidays a year from 2015 to 2020, Christmas included."""
    holidays = bank_holidays(nation="england-and-wales")
    for year in range(2015, 2021):
        assert sum(day.year == year for day in holidays) >= 8
    assert date(2016, 12, 27) in holidays  # 25 December 2016 was a Sunday, so the substitute day
    assert date(2015, 12, 25) in holidays
    assert date(2020, 12, 28) in holidays


def test_the_flag_is_1_on_a_known_bank_holiday_before_2021_for_every_series() -> None:
    """The file `bank_holidays.json` starts in 2021, so the flag must come from the rules."""
    frame = pl.DataFrame(
        {"series_id": SERIES, "local_date": [date(2020, 12, 25)] * len(SERIES)}
    ).with_columns(public_holiday_flag=pl.lit(0.0))
    flagged = with_public_holiday_flag(frame=frame)
    assert flagged["public_holiday_flag"].to_list() == [1.0] * len(SERIES)
    assert flagged["series_id"].to_list() == SERIES


def test_the_scotland_rule_matches_govuk_for_2021_to_2029_and_adds_the_2026_one_off() -> None:
    """The Scottish groups read Scotland's calendar, never England and Wales's."""
    scotland = bank_holidays(nation="scotland")
    expected = {date.fromisoformat(day) for day in GOV_UK_SCOTLAND}
    ruled = {day for day in scotland if 2021 <= day.year <= 2029}
    assert ruled == expected
    assert date(2026, 6, 15) in SCOTLAND_ONE_OFFS
    england = bank_holidays(nation="england-and-wales")
    assert date(2026, 6, 15) not in england
    table = flag_table(days=[date(2018, 11, 30), date(2018, 4, 2)], series=("GB", "_N"))
    flags = {(r["series_id"], r["local_date"]): r["public_holiday_flag"] for r in table.to_dicts()}
    assert flags[("_N", date(2018, 11, 30))] == 1.0  # St Andrew's Day
    assert flags[("GB", date(2018, 11, 30))] == 0.0
    assert flags[("_N", date(2018, 4, 2))] == 0.0  # Easter Monday is not a Scottish bank holiday
    assert flags[("GB", date(2018, 4, 2))] == 1.0


def test_the_rules_agree_with_the_govuk_file_where_it_is_stored() -> None:
    """With the file given, `bank_holidays` raises if the rules and GOV.UK disagree."""
    from e00799_world import INPUT_ARCHIVES, source_dir

    path = source_dir(settings=SETTINGS) / INPUT_ARCHIVES["bank_holidays"]
    if not path.exists():
        pytest.skip("experiment 793's bank-holiday file is not in the data folder")
    assert bank_holidays(nation="england-and-wales", path=path)
    assert bank_holidays(nation="scotland", path=path)


# --- The column map and the layouts -------------------------------------------------------------


def test_the_column_map_gives_every_ens_weather_mean_a_source() -> None:
    """K1's 11 ENS means come from a table column; the 2 products come from the capacity."""
    assert set(ENS_COLUMN_MAP) == set(ens_mean_columns())
    assert len(ENS_COLUMN_MAP) == 11
    assert [source.table for source in ENS_COLUMN_MAP.values()].count("cams") == 1
    for column in CAPACITY_PRODUCT_COLUMNS:
        assert column not in ENS_COLUMN_MAP


def test_step_0_reads_the_same_columns_in_the_same_order_as_the_ens_step() -> None:
    """Step 0's layout is the ENS layout without the mixer, so the frozen encoders' widths match."""
    for arm in D1_ARMS:
        ens_layout = step0_layout(settings=SETTINGS, arm=arm, step=STEPS_PRETRAINED[1])
        pre = step0_layout(settings=SETTINGS, arm=arm, step=STEPS_PRETRAINED[0])
        assert pre.mixer == ()
        assert pre.weather == ens_layout.weather
        assert pre.history == ens_layout.history
        assert pre.datetime == ens_layout.datetime
        assert ens_layout.features[: pre.n_features] == pre.features
        assert pre.expected == ens_layout.expected
    layout = layout_for(settings=SETTINGS, arm=P, step=STEPS_PRETRAINED[1])
    assert len(layout.history) == 11
    assert set(layout.datetime) == {*DATETIME_COLUMNS, "solar_capacity_gw", "wind_capacity_gw"}
    assert len(DATETIME_COLUMNS) == 17
    assert set(layout.weather) == {*ens_mean_columns(), *CAPACITY_PRODUCT_COLUMNS}
    assert len(LAG_BLOCK) == 9
    assert LAG_BLOCK[:6] == (
        "day_lag_value",
        "day_lag_missing",
        "day_lag_age",
        "week_lag_value",
        "week_lag_missing",
        "week_lag_age",
    )
    fallback = "week_lag_fallback_flag"
    assert fallback in layout.mixer
    assert fallback not in step0_layout(settings=SETTINGS, arm=P, step=STEPS_PRETRAINED[0]).features


def test_the_step_0_source_covers_the_history_and_weather_columns_of_the_layout() -> None:
    """`weather_columns` lists the 11 ENS means and the 11 history columns the tables supply."""
    columns = weather_columns(country=COUNTRY)
    layout = layout_for(settings=SETTINGS, arm=P, step=STEPS_PRETRAINED[1])
    assert len(columns) == 22
    assert set(layout.history) <= set(columns)
    assert set(ens_mean_columns()) <= set(columns)


# --- Cut-offs and the arms ---------------------------------------------------------------------


def test_step_0_stops_7_days_before_the_fold_and_the_3_month_arm_3_months_before() -> None:
    """The 7-day rule is K1-P's; experiment 798's 3-month rule is the sensitivity arm's."""
    assert step0_cutoff_date(arm=P, month="2025-07") == date(2025, 6, 24)
    assert step0_cutoff_date(arm=THREE_MONTH, month="2025-07") == date(2025, 4, 1)
    assert step0_cutoff_date(arm=THREE_MONTH, month="2025-01") == date(2024, 10, 1)
    assert step0_cutoff_date(arm=P, month="2025-03") == date(2025, 2, 22)


def test_the_d1_stages_plan_the_planned_numbers_of_chains() -> None:
    """D1a 12, D1b 111, D1d 123, D1e 12, the control check 3, and the K1 re-run 123."""
    counts = {
        phase: len(plan_jobs_d1(settings=SETTINGS, phase=phase))
        for phase in ("D1ctl", "D1rerun", "D1a", "D1b", "D1c", "D1d", "D1e")
    }
    assert counts == {
        "D1ctl": 3,
        "D1rerun": 123,
        "D1a": 12,
        "D1b": 111,
        "D1c": 123,
        "D1d": 123,
        "D1e": 12,
    }
    a = {job.month for job in plan_jobs_d1(settings=SETTINGS, phase="D1a")}
    b = {job.month for job in plan_jobs_d1(settings=SETTINGS, phase="D1b")}
    assert not a & b
    assert a | b == set(COUNTRY.dev_months)
    assert {job.month for job in plan_jobs_d1(settings=SETTINGS, phase="D1ctl")} == {"2025-07"}
    assert {job.arm for job in plan_jobs_d1(settings=SETTINGS, phase="D1e")} == {P_3MONTH_ARM}
    assert D1Arm in {type(arm) for arm in D1_ARMS}
    assert [arm.step0_source for arm in D1_ARMS if arm.name == PLACEBO_ARM] == ["placebo"]
    assert [arm.corrected_holidays for arm in D1_ARMS if arm.name == RERUN_ARM] == [False]


def test_the_pre_trained_arms_run_three_steps_with_the_planned_settings() -> None:
    """Step 0 trains at 5e-4 for up to 60 epochs; later steps freeze the encoders."""
    pre, ens, fine = STEPS_PRETRAINED
    assert (pre.rows, pre.lr, pre.max_epochs, pre.patience) == (STEP0_ROWS, 5e-4, 60, 8)
    assert (ens.fresh_mixer_lr, ens.lr, ens.frozen_encoders, ens.max_epochs) == (
        5e-4,
        2e-4,
        True,
        60,
    )
    assert (fine.frozen_encoders, fine.half_life_days, fine.embargo_days, fine.window_days) == (
        True,
        90.0,
        7,
        730,
    )
    assert (fine.down_weight_days, fine.down_weight, fine.max_epochs, fine.patience) == (
        7,
        0.5,
        60,
        8,
    )
    assert knot_freeze_index(arm=P) == 1


# --- The weather tables ------------------------------------------------------------------------


def write_tables(
    *, folder: Path, first: datetime, last: datetime, nan_at: datetime | None = None
) -> tuple[Path, Path]:
    """Write synthetic ERA5 (hourly) and CAMS (15-minute) tables for two series.

    The ERA5 value of each variable is `SCALE` times its hour offset from `first`, so a test can
    read which stamps a label used. The CAMS value is `SCALE` times the 15-minute index. The
    scale keeps every value inside the plausible range of its unit.
    """
    stamps = pl.datetime_range(first, last, interval="1h", eager=True, time_zone="UTC")
    steps = np.arange(len(stamps), dtype=float) * SCALE
    era5 = []
    for series in SERIES[:2]:
        frame = pl.DataFrame(
            {
                "series_id": series,
                "time": stamps,
                "t2m_k": 273.15 + steps,
                "d2m_k": 270.15 + steps,
                "u10_m_s": steps,
                "v10_m_s": steps * 0.0,
                "u100_m_s": steps * 2,
                "v100_m_s": steps * 0.0,
                "strd_w_m2": 300.0 + steps,
                "tp_mm": steps,
                "t925_k": 275.15 + steps,
                "inversion_k": steps * 0.1,
                "expver_instant": "0001",
            }
        )
        era5.append(frame)
    era5_frame = pl.concat(era5)
    if nan_at is not None:
        era5_frame = era5_frame.with_columns(
            t2m_k=pl.when(pl.col("time") == pl.lit(nan_at).dt.replace_time_zone("UTC"))
            .then(float("nan"))
            .otherwise(pl.col("t2m_k"))
        )
    era5_path = folder / "era5.parquet"
    era5_frame.write_parquet(era5_path)
    quarters = pl.datetime_range(first, last, interval="15m", eager=True, time_zone="UTC")
    cams = pl.concat(
        [
            pl.DataFrame(
                {
                    "series_id": series,
                    "time": quarters,
                    "ghi_w_m2": np.arange(len(quarters), dtype=float) * SCALE,
                }
            )
            for series in SERIES[:2]
        ]
    )
    cams_path = folder / "cams.parquet"
    cams.write_parquet(cams_path)
    return era5_path, cams_path


SCALE = 0.01
"""The step of each synthetic table value (see `write_tables`)."""


def read_synthetic(
    tmp_path: Path, *, end: datetime, sealed: bool = False, **kwargs: Any
) -> pl.DataFrame:
    """Write the synthetic tables, with 20 days of 2026-05 and 2026-06, and read them."""
    first = datetime(2026, 5, 20)
    era5, cams = write_tables(folder=tmp_path, first=first, last=datetime(2026, 6, 10), **kwargs)
    weather = read_hourly_weather(
        settings=SETTINGS, end=end, sealed=sealed, era5_path=era5, cams_path=cams
    )
    assert isinstance(weather, pl.DataFrame)
    return weather


def test_era5_stamps_join_to_naive_utc_hours_and_instants_average_the_bounding_stamps(
    tmp_path: Path,
) -> None:
    """A tz-aware UTC stamp becomes a naive UTC label; a temperature is the mean of two stamps."""
    first = datetime(2026, 5, 20)
    end = datetime(2026, 5, 25)
    weather = read_synthetic(tmp_path, end=end).filter(pl.col("series_id") == SERIES[0])
    assert weather["time"].dtype == pl.Datetime("us")
    dtype = weather["time"].dtype
    assert isinstance(dtype, pl.Datetime)
    assert dtype.time_zone is None
    row = weather.filter(pl.col("time") == datetime(2026, 5, 22, 6)).row(0, named=True)
    hour = (datetime(2026, 5, 22, 6) - first).total_seconds() / 3600
    # t2m of stamps t and t+1h is SCALE * hour and SCALE * (hour + 1) above 273.15 K.
    assert row["temperature_2m_mean"] == pytest.approx(SCALE * (hour + 0.5))
    assert row["wind_u_100m_mean"] == pytest.approx(2 * SCALE * (hour + 0.5))
    # An accumulation stamped at the end of its hour labels the hour's start (label shift -1 h).
    assert row["precipitation_surface_mean"] == pytest.approx(SCALE * (hour + 1))
    assert row["downward_long_wave_radiation_flux_surface_mean"] == pytest.approx(
        300 + SCALE * (hour + 1)
    )


def test_cams_irradiance_is_the_mean_of_the_four_stamps_that_end_each_hour(tmp_path: Path) -> None:
    """A CAMS hour is stamped by the end of its last 15 minutes and labelled by its start."""
    first = datetime(2026, 5, 20)
    weather = read_synthetic(tmp_path, end=datetime(2026, 5, 25)).filter(
        pl.col("series_id") == SERIES[0]
    )
    label = datetime(2026, 5, 22, 6)
    index = int((label - first).total_seconds() // 900)  # the 15-minute index of the label
    expected = SCALE * np.mean([index + 1, index + 2, index + 3, index + 4])
    value = weather.filter(pl.col("time") == label)[
        "downward_short_wave_radiation_flux_surface_mean"
    ]
    assert value.item() == pytest.approx(expected)


def test_a_read_never_uses_a_stamp_at_or_after_the_cut_off(tmp_path: Path) -> None:
    """Every label's stamps are before `end`: the last hourly mean needs the stamp one hour on."""
    end = datetime(2026, 5, 25)
    weather = read_synthetic(tmp_path, end=end)
    latest = weather.filter(pl.col("temperature_2m_mean").is_not_null())["time"].max()
    assert latest == end - timedelta(hours=2)  # the label's stamp t+1h is the last one before end
    # The accumulated variables label by stamp - 1 h, so their last label is end - 2 h as well.
    acc = weather.filter(pl.col("precipitation_surface_mean").is_not_null())["time"].max()
    assert acc == end - timedelta(hours=2)
    # CAMS: the hour whose last stamp is end itself is excluded (three of its four stamps remain).
    cams = weather.filter(pl.col("downward_short_wave_radiation_flux_surface_mean").is_not_null())[
        "time"
    ].max()
    assert cams == end - timedelta(hours=2)
    assert top(weather, "time") < end


def test_the_sealed_filter_drops_every_stamp_from_the_first_sealed_month(tmp_path: Path) -> None:
    """With the cut-off after 2026-06-01, a read still stops before the sealed months."""
    end = datetime(2026, 6, 8)
    closed = read_synthetic(tmp_path, end=end)
    assert top(closed, "time") < datetime(2026, 6, 1)
    opened = read_synthetic(tmp_path, end=end, sealed=True)
    assert top(opened, "time") > datetime(2026, 6, 1)


def test_a_nan_in_a_table_becomes_null_and_an_implausible_value_raises(tmp_path: Path) -> None:
    """The standardiser raises on NaN, so the reader turns NaN into null and checks the ranges."""
    nan_at = datetime(2026, 5, 22, 6)
    weather = read_synthetic(tmp_path, end=datetime(2026, 5, 25), nan_at=nan_at)
    assert weather.select(pl.col("temperature_2m_mean").is_nan().sum()).item() == 0
    assert weather.filter(pl.col("time") == nan_at)["temperature_2m_mean"].is_null().all()
    assert (
        weather.filter(pl.col("time") == nan_at - timedelta(hours=1))["temperature_2m_mean"]
        .is_null()
        .all()
    )
    assert_finite_or_null(frame=weather, columns=tuple(ENS_COLUMN_MAP))
    hot = weather.with_columns(temperature_2m_mean=pl.lit(300.0))
    with pytest.raises(ValueError, match="plausible"):
        weather_module.assert_plausible(weather=hot)
    with pytest.raises(ValueError, match=r"NaN or an infinite"):
        assert_finite_or_null(
            frame=weather.with_columns(wind_u_10m_mean=pl.lit(float("inf"))),
            columns=("wind_u_10m_mean",),
        )


def test_a_missing_table_is_reported_and_a_wrong_schema_raises(tmp_path: Path) -> None:
    """The launcher reads `weather_tables_problem`; the readers check the planned columns."""
    problem = weather_module.weather_tables_problem(
        era5_path=tmp_path / "e.parquet", cams_path=tmp_path / "c.parquet"
    )
    assert problem is not None
    assert "e.parquet" in problem
    assert "c.parquet" in problem
    era5, cams = write_tables(
        folder=tmp_path, first=datetime(2026, 5, 20), last=datetime(2026, 5, 22)
    )
    lax = {"first_needed": None, "last_needed": None, "min_rows": 1}
    assert weather_module.weather_tables_problem(era5_path=era5, cams_path=cams, **lax) is None
    short = weather_module.weather_tables_problem(
        era5_path=era5,
        cams_path=cams,
        first_needed=datetime(2015, 1, 1, 1),
        last_needed=datetime(2026, 6, 1),
        min_rows=1_000_000,
    )
    assert short is not None
    assert "fewer than" in short
    assert "starts at" in short
    assert "ends at" in short
    no_column = tmp_path / "no_column.parquet"
    pl.read_parquet(era5).drop("tp_mm").write_parquet(no_column)
    lacking = weather_module.weather_tables_problem(era5_path=no_column, cams_path=cams, **lax)
    assert lacking is not None
    assert "tp_mm" in lacking
    assert (
        datetime.combine(
            e00799_d1_step0.month_start(month=SETTINGS.country.dev_months[-1]), datetime.min.time()
        )
        == weather_module.LAST_WEATHER_STAMP
    )
    bad = tmp_path / "bad.parquet"
    pl.read_parquet(era5).drop("u100_m_s").write_parquet(bad)
    with pytest.raises(ValueError, match="u100_m_s"):
        read_hourly_weather(
            settings=SETTINGS,
            end=datetime(2026, 5, 22),
            sealed=False,
            era5_path=bad,
            cams_path=cams,
        )


def test_the_cams_unit_check_raises_on_a_table_a_quarter_the_size() -> None:
    """A table in Wh/m^2 per 15 minutes peaks at a quarter of W/m^2; a year of it is refused."""
    times = pl.datetime_range(
        datetime(2020, 1, 1), datetime(2020, 12, 31), interval="1h", eager=True
    )
    base = {name: np.full(len(times), 1.0) for name in ENS_COLUMN_MAP}
    base["downward_long_wave_radiation_flux_surface_mean"] = np.full(len(times), 280.0)
    base["temperature_2m_mean"] = np.full(len(times), 10.0)
    frame = pl.DataFrame({"series_id": "GB", "time": times, **base})
    low = frame.with_columns(
        downward_short_wave_radiation_flux_surface_mean=pl.lit(240.0),
        precipitation_surface_mean=pl.lit(0.0),
    )
    with pytest.raises(ValueError, match="Wh/m"):
        weather_module.assert_plausible(weather=low)
    ok = low.with_columns(downward_short_wave_radiation_flux_surface_mean=pl.lit(900.0))
    weather_module.assert_plausible(weather=ok)


# --- The history columns -----------------------------------------------------------------------


def hourly_weather(*, first: datetime, last: datetime, series: list[str]) -> pl.DataFrame:
    """Return plausible synthetic hourly weather: a daily temperature cycle and a daytime sun."""
    times = pl.datetime_range(first, last, interval="1h", eager=True).cast(pl.Datetime("us"))
    hours = np.arange(len(times))
    pieces = []
    for index, name in enumerate(series):
        phase = 2 * np.pi * (hours % 24) / 24
        temperature = 8 + 4 * np.sin(phase - np.pi / 2) + 0.02 * hours % 7 + index * 0.1
        values = {
            "temperature_2m_mean": temperature,
            "dew_point_temperature_2m_mean": temperature - 3,
            "downward_short_wave_radiation_flux_surface_mean": np.clip(
                400 * np.sin(phase - np.pi / 2), 0, None
            ),
            "downward_long_wave_radiation_flux_surface_mean": np.full(len(hours), 280.0),
            "wind_u_10m_mean": 2 + np.sin(hours / 30),
            "wind_v_10m_mean": 1 + np.cos(hours / 40),
            "wind_u_100m_mean": 4 + np.sin(hours / 30),
            "wind_v_100m_mean": 2 + np.cos(hours / 40),
            "precipitation_surface_mean": np.full(len(hours), 0.1),
            "temperature_925hpa_mean": temperature - 2,
            "t925_minus_t2m_mean": np.full(len(hours), -2.0),
        }
        pieces.append(pl.DataFrame({"series_id": name, "time": times, **values}))
    return pl.concat(pieces)


def test_the_history_of_a_day_is_the_same_whatever_later_weather_exists() -> None:
    """A mid-day check: a day's 11 history columns use only that day and the 14 warm-up days."""
    series = SERIES[:2]
    country = COUNTRY
    short = hourly_weather(first=datetime(2015, 1, 1), last=datetime(2015, 2, 1, 23), series=series)
    long = hourly_weather(first=datetime(2015, 1, 1), last=datetime(2015, 2, 10, 23), series=series)
    kwargs = {"first_day": date(2015, 2, 1), "last_day": date(2015, 2, 1)}
    with_short = history_frame(country=_with_series(country, series), weather=short, **kwargs)
    with_long = history_frame(country=_with_series(country, series), weather=long, **kwargs)
    assert with_short.height == 24 * len(series)
    assert with_short.equals(with_long)
    day = short.filter(
        (pl.col("series_id") == series[0]) & (pl.col("time") >= datetime(2015, 2, 1))
    )["temperature_2m_mean"]
    row = with_short.filter(pl.col("series_id") == series[0])
    assert row["day_min_temperature"].unique().item() == pytest.approx(day.min())
    assert row["day_max_temperature"].unique().item() == pytest.approx(day.max())
    assert row.drop_nulls().height == 24
    names = [name for name in with_short.columns if name not in {"series_id", "time"}]
    assert len(names) == 11
    assert with_short.select(pl.col(names).is_nan().any()).row(0) == (False,) * 11


def _with_series(country: Any, series: list[str]) -> Any:
    """Return the country settings restricted to the given series (a test's smaller panel)."""
    from dataclasses import replace

    national, *regions = series
    return replace(
        country,
        national_series_id=national,
        regional_series={name: name for name in regions},
    )


def test_a_day_with_a_missing_hour_in_its_window_gets_no_history_row() -> None:
    """A null or absent temperature in the 14-day window drops the day, never an interpolation."""
    series = SERIES[:2]
    weather = hourly_weather(
        first=datetime(2015, 1, 1), last=datetime(2015, 2, 10, 23), series=series
    )
    hole = weather.filter(
        ~((pl.col("time") == datetime(2015, 1, 25, 5)) & (pl.col("series_id") == series[0]))
    )
    result = history_frame(
        country=_with_series(COUNTRY, series),
        weather=hole,
        first_day=date(2015, 1, 29),
        last_day=date(2015, 2, 3),
    )
    assert (
        result.is_empty()
    )  # every window of 29 January to 3 February holds the hole of 25 January
    later = history_frame(
        country=_with_series(COUNTRY, series),
        weather=hole,
        first_day=date(2015, 2, 7),
        last_day=date(2015, 2, 10),
    )
    assert later["time"].min() == datetime(
        2015, 2, 9
    )  # the hole leaves the windows from 9 February


# --- The placebo -------------------------------------------------------------------------------


def test_the_derangement_has_no_fixed_point_and_is_the_same_for_every_seed() -> None:
    """The donor years are drawn from the month, so every seed of a fold shares one permutation."""
    first = draw_donor_years(
        month="2025-07",
        demand_first=FIRST_DEMAND_DAY,
        cutoff=date(2025, 6, 24),
        weather_first=date(2015, 1, 1),
        warm_up_days=14,
    )
    second = draw_donor_years(
        month="2025-07",
        demand_first=FIRST_DEMAND_DAY,
        cutoff=date(2025, 6, 24),
        weather_first=date(2015, 1, 1),
        warm_up_days=14,
    )
    assert first == second
    assert all(year != donor for year, donor in first.permutation.items())
    assert sorted(first.permutation) == sorted(first.permutation.values())
    assert set(first.partial) == {2015, 2025} - set(first.full)
    assert all(first.partial[year] != year for year in first.partial)
    assert set(first.partial.values()) <= set(first.full)
    other = draw_donor_years(
        month="2025-08",
        demand_first=FIRST_DEMAND_DAY,
        cutoff=date(2025, 7, 25),
        weather_first=date(2015, 1, 1),
        warm_up_days=14,
    )
    assert other.permutation != first.permutation
    with pytest.raises(ValueError, match="at least 2"):
        derange(years=[2016], rng=random.Random(1))


def test_a_week_53_day_takes_week_52_of_a_donor_year_without_a_week_53() -> None:
    """The donor date has the same ISO week and weekday; week 53 falls back to week 52."""
    donors = DonorYears(
        full=(2016, 2017), permutation={2016: 2017, 2017: 2016}, partial={2015: 2016}
    )
    day = date(2015, 12, 31)  # ISO 2015-W53-4
    assert day.isocalendar().week == 53
    assert donor_date(day=day, donors=donors) == date.fromisocalendar(2016, 52, 4)
    assert donor_date(day=date(2016, 3, 2), donors=donors) == date.fromisocalendar(
        2017, date(2016, 3, 2).isocalendar().week, 3
    )


# --- The step-0 frames of a fold ----------------------------------------------------------------


MONTH = "2018-07"
CUTOFF = date(2018, 6, 24)


@pytest.fixture(scope="module")
def synthetic_step0() -> tuple[Step0Rows, pl.DataFrame]:
    """Return the step-0 frames of fold 2018-07 from synthetic base, weather, and history."""
    weather = hourly_weather(
        first=datetime(2015, 1, 1), last=datetime(2018, 6, 23, 21), series=SERIES
    )
    history = history_frame(
        country=COUNTRY,
        weather=weather,
        first_day=FIRST_DEMAND_DAY,
        last_day=CUTOFF - timedelta(days=1),
    )
    hours = pl.datetime_range(
        datetime(2015, 1, 15), datetime(2018, 6, 23, 23), interval="1h", eager=True
    ).cast(pl.Datetime("us"))
    rows = pl.DataFrame({"time": hours}).join(pl.DataFrame({"series_id": SERIES}), how="cross")
    rng = np.random.default_rng(0)
    base = rows.with_columns(
        **local_columns(settings=COUNTRY, time=pl.col("time")),
        target_mw=pl.Series(rng.normal(20000, 3000, rows.height)),
        solar_capacity_gw=pl.lit(2.0),
        wind_capacity_gw=pl.lit(3.0),
        **{name: pl.lit(0.5) for name in DATETIME_COLUMNS},
    )
    base = mask_regional_targets(frame=base)
    layout = step0_layout(settings=SETTINGS, arm=P, step=STEPS_PRETRAINED[0])
    result = assemble_step0(
        settings=SETTINGS,
        base=base,
        weather=weather,
        history=history,
        month=MONTH,
        cutoff=CUTOFF,
        layout=layout,
    )
    return result, base


def test_k1_p_and_the_placebo_have_the_same_number_of_step_0_rows(
    synthetic_step0: tuple[Step0Rows, pl.DataFrame],
) -> None:
    """A demand day with a null feature in either arm is dropped from both."""
    step0, _ = synthetic_step0
    layout = step0_layout(settings=SETTINGS, arm=P, step=STEPS_PRETRAINED[0])
    train_p, held_p = select_step0_rows(
        settings=SETTINGS, frame=step0.frames["era5"], month=MONTH, cutoff=CUTOFF, layout=layout
    )
    train_c, held_c = select_step0_rows(
        settings=SETTINGS, frame=step0.frames["placebo"], month=MONTH, cutoff=CUTOFF, layout=layout
    )
    assert (train_p.height, held_p.height) == (train_c.height, held_c.height)
    assert train_p.height > 20_000  # the national series only: no group target before 2020-08-10
    assert train_p[WEATHER_TIME].equals(train_p["time"])
    assert not train_c[WEATHER_TIME].equals(train_c["time"])
    assert step0.frames["era5"].height == step0.frames["placebo"].height


def test_the_placebo_reads_the_donor_date_weather_and_keeps_the_demand_date_lags_and_targets(
    synthetic_step0: tuple[Step0Rows, pl.DataFrame],
) -> None:
    """Weather moves with the donor ISO week and weekday; the target and the calendar stay."""
    step0, _ = synthetic_step0
    placebo = step0.frames["placebo"].filter(pl.col("series_id") == "GB").sort("time")
    own = step0.frames["era5"].filter(pl.col("series_id") == "GB").sort("time")
    assert placebo["target_mw"].equals(own["target_mw"])
    assert placebo["public_holiday_flag"].equals(own["public_holiday_flag"])
    day = date(2016, 3, 2)
    donor = donor_date(day=day, donors=step0.donors)
    got = placebo.filter(pl.col("local_date") == day)
    assert got[WEATHER_TIME].dt.date().unique().to_list() == [donor]
    assert got["local_hour"].to_list() == list(range(24))
    ref = own.filter(pl.col("local_date") == donor)
    assert got["temperature_2m_mean"].to_list() == ref["temperature_2m_mean"].to_list()
    # The capacity products use the donor weather times the demand date's capacity.
    assert got["solar_times_capacity"].to_list() == pytest.approx(
        (ref["downward_short_wave_radiation_flux_surface_mean"] * 2.0).to_list()
    )


def test_the_regional_targets_are_masked_before_2020_08_10_whatever_the_donor_year(
    synthetic_step0: tuple[Step0Rows, pl.DataFrame],
) -> None:
    """Group rows before 2020-08-10 have no target; the national series keeps its own."""
    step0, base = synthetic_step0
    for kind in ("era5", "placebo"):
        frame = step0.frames[kind]
        early = frame.filter(pl.col("local_date") < REGIONAL_FIRST_DAY)
        assert early.filter(pl.col("series_id") != "GB")["target_mw"].null_count() == (
            early.filter(pl.col("series_id") != "GB").height
        )
        assert early.filter(pl.col("series_id") == "GB")["target_mw"].null_count() == 0
        late = frame.filter(pl.col("local_date") >= REGIONAL_FIRST_DAY)
        assert late["target_mw"].null_count() == 0
    layout = step0_layout(settings=SETTINGS, arm=P, step=STEPS_PRETRAINED[0])
    train, held = select_step0_rows(
        settings=SETTINGS, frame=step0.frames["placebo"], month=MONTH, cutoff=CUTOFF, layout=layout
    )
    used = pl.concat([train, held])
    assert used.filter(pl.col("local_date") < REGIONAL_FIRST_DAY)[
        "series_id"
    ].unique().to_list() == ["GB"]
    assert (
        base.filter(pl.col("local_date") < REGIONAL_FIRST_DAY)
        .filter(pl.col("series_id") == "_A")["target_mw"]
        .null_count()
        == base.filter(pl.col("local_date") < REGIONAL_FIRST_DAY)
        .filter(pl.col("series_id") == "_A")
        .height
    )


def test_the_held_week_split_never_reaches_past_the_cut_off_and_is_one_week_in_12(
    synthetic_step0: tuple[Step0Rows, pl.DataFrame],
) -> None:
    """Held weeks are those with week index 11 modulo 12 from 2020-10-12, extended back to 2015."""
    step0, _ = synthetic_step0
    layout = step0_layout(settings=SETTINGS, arm=P, step=STEPS_PRETRAINED[0])
    train, held = select_step0_rows(
        settings=SETTINGS, frame=step0.frames["era5"], month=MONTH, cutoff=CUTOFF, layout=layout
    )
    assert top(held, "local_date") < CUTOFF
    assert top(train, "local_date") < CUTOFF
    assert bottom(train, "local_date") >= FIRST_DEMAND_DAY
    days = pl.DataFrame(
        {"day": pl.date_range(date(2015, 1, 15), date(2020, 10, 11), interval="1d", eager=True)}
    )
    flags = days.with_columns(held=held_week(dates=pl.col("day")))
    assert flags["held"].mean() == pytest.approx(1 / 12, abs=0.01)
    assert days.select(held_week(dates=pl.lit(date(2020, 10, 12)))).item() is False
    assert days.select(held_week(dates=pl.lit(date(2020, 10, 5)))).item() is True
    assert held.filter(pl.col("local_date") < date(2020, 1, 1)).height > 0
    weeks = (
        held.select(
            ((pl.col("local_date") - pl.lit(date(2020, 10, 12))).dt.total_days() // 7).unique()
        )
        .to_series()
        .to_list()
    )
    assert all(week % 12 == 11 for week in weeks)


def test_no_step_0_input_is_not_finite_and_a_day_with_a_null_feature_is_dropped(
    synthetic_step0: tuple[Step0Rows, pl.DataFrame],
) -> None:
    """The standardiser raises on a NaN; the frame holds null, never NaN or infinity."""
    step0, _ = synthetic_step0
    layout = step0_layout(settings=SETTINGS, arm=P, step=STEPS_PRETRAINED[0])
    for frame in step0.frames.values():
        assert_finite_or_null(frame=frame, columns=layout.expected)
    broken = step0.frames["era5"].with_columns(
        temperature_2m_mean=pl.when(
            (pl.col("series_id") == "GB") & (pl.col("local_date") == date(2017, 5, 5))
        )
        .then(None)
        .otherwise(pl.col("temperature_2m_mean"))
    )
    flagged = e00799_d1_step0.flag_usable_days(
        frames={"era5": broken, "placebo": step0.frames["placebo"]}, columns=layout.features
    )
    day = flagged["placebo"].filter(
        (pl.col("series_id") == "GB") & (pl.col("local_date") == date(2017, 5, 5))
    )
    assert not day[USABLE_DAY].any()
    other = flagged["era5"].filter(
        (pl.col("series_id") == "GB") & (pl.col("local_date") == date(2017, 5, 6))
    )
    assert other[USABLE_DAY].all()


def test_step_0_never_reads_at_or_after_its_cut_off(
    synthetic_step0: tuple[Step0Rows, pl.DataFrame],
) -> None:
    """`assert_before_cutoff` accepts the rows and raises for a weather time at the cut-off."""
    step0, _ = synthetic_step0
    layout = step0_layout(settings=SETTINGS, arm=P, step=STEPS_PRETRAINED[0])
    train, held = select_step0_rows(
        settings=SETTINGS, frame=step0.frames["era5"], month=MONTH, cutoff=CUTOFF, layout=layout
    )
    rows = pl.concat([train, held])
    latest = assert_before_cutoff(settings=SETTINGS, rows=rows, cutoff=CUTOFF)
    assert datetime.fromisoformat(latest["latest_demand_time"]).replace(tzinfo=None) < datetime(
        2018, 6, 24
    )
    late = rows.with_columns(**{WEATHER_TIME: pl.col(WEATHER_TIME) + timedelta(days=40)})
    with pytest.raises(OriginError):
        assert_before_cutoff(settings=SETTINGS, rows=late, cutoff=CUTOFF)
    assert rows_within_months(rows=rows, month=MONTH) > 0
    assert rows_within_months(rows=rows, month=MONTH, months=1) < rows_within_months(
        rows=rows, month=MONTH
    )


def test_the_products_use_the_100_m_wind_speed_and_the_capacity_of_the_demand_date() -> None:
    """`wind_times_capacity` is sqrt(u^2 + v^2) of the 100 m means times the wind capacity (GW)."""
    frame = pl.DataFrame(
        {
            "wind_u_100m_mean": [3.0],
            "wind_v_100m_mean": [4.0],
            "downward_short_wave_radiation_flux_surface_mean": [500.0],
            "solar_capacity_gw": [10.0],
            "wind_capacity_gw": [2.0],
        }
    )
    out = add_products(frame=frame)
    assert out["wind_times_capacity"].item() == pytest.approx(10.0)
    assert out["solar_times_capacity"].item() == pytest.approx(5000.0)


# --- The ND lags and the capacity ---------------------------------------------------------------


def nd_vintages_frame(*, first: datetime, last: datetime) -> pl.DataFrame:
    """Return ND vintages published at each hour's end, for the national series."""
    times = pl.datetime_range(first, last, interval="1h", eager=True).cast(pl.Datetime("us"))
    return pl.DataFrame(
        {
            "series_id": "GB",
            "time": times,
            "published_at": times + timedelta(hours=1),
            "cdca_run_number": pl.Series([0] * len(times), dtype=pl.Int16),
            "settlement_run": "ND",
            "value_mw": np.arange(len(times), dtype=float),
        }
    )


def test_the_day_lag_of_nd_is_never_null_and_its_age_histogram_is_k1s() -> None:
    """ND is published at the hour's end, so the K1 lag rule gives 1 or 2 days, as for INDO."""
    vintages = nd_vintages_frame(first=datetime(2020, 9, 1), last=datetime(2020, 10, 31, 23))
    hours = pl.datetime_range(
        datetime(2020, 10, 15), datetime(2020, 10, 24, 23), interval="1h", eager=True
    ).cast(pl.Datetime("us"))
    frame = (
        pl.DataFrame({"time": hours, "series_id": "GB"})
        .with_columns(
            origin_time=pl.col("time").dt.truncate("1d")
            - pl.duration(days=1)
            + pl.duration(hours=9),
        )
        .with_columns(measured_cutoff=pl.col("origin_time") - pl.duration(hours=1))
    )
    lagged = add_day_lag(frame=frame, vintages=vintages)
    assert lagged["day_lag_mw"].null_count() == 0
    age = ((lagged["time"] - lagged["day_lag_time"]).dt.total_hours() // 24).value_counts()
    counts = dict(zip(age["time"].to_list(), age["count"].to_list(), strict=True))
    days = 10
    assert counts == {1: 8 * days, 2: 16 * days}


def test_raw_nd_of_2016_equals_the_hourly_nd_of_793_and_the_2015_2016_join_is_whole() -> None:
    """The raw 2016 file's hourly ND equals `nd_settlement_mw` wherever 793's table has a row."""
    from e00799_d1_sources import hourly_nd, missing_hours, read_half_hours
    from e00799_world import source_dir

    source = source_dir(settings=SETTINGS)
    table = source / "tables" / "national_hourly.parquet"
    if not (source / "inputs" / "neso_historic_demand" / "_year_cache" / "2016.parquet").exists():
        pytest.skip("experiment 793's raw yearly files are not in the data folder")
    half_hours = read_half_hours(
        source=source, first_day=date(2015, 12, 20), last_day=date(2016, 12, 31)
    )
    hourly = hourly_nd(half_hours=half_hours)
    assert (
        missing_hours(hourly=hourly, first=datetime(2015, 12, 20), last=datetime(2016, 12, 31, 23))
        == []
    )
    boundary = hourly.filter(
        (pl.col("time") >= datetime(2015, 12, 31, 23)) & (pl.col("time") <= datetime(2016, 1, 1, 1))
    )
    assert boundary.height == 3
    stored = pl.read_parquet(table).select("time", "nd_settlement_mw").drop_nulls()
    joined = hourly.join(stored, on="time", how="inner").filter(
        pl.col("time") >= datetime(2016, 3, 1)
    )
    assert joined.height > 7000
    assert (
        top(
            joined.select(difference=(pl.col("nd_mw") - pl.col("nd_settlement_mw")).abs()),
            "difference",
        )
        < 1e-6
    )


def age_histogram(*, frame: pl.DataFrame) -> dict[int, float]:
    """Return the share of national rows by day-lag age in days, for rows after 2020-10-15."""
    national = frame.filter(
        (pl.col("series_id") == "GB") & (pl.col("local_date") > date(2020, 10, 15))
    )
    ages = ((national["time"] - national["day_lag_time"]).dt.total_hours() // 24).value_counts()
    return {
        int(age): count / national.height
        for age, count in zip(ages["time"].to_list(), ages["count"].to_list(), strict=True)
    }


def test_the_day_lag_ages_of_step_0_rows_match_those_of_the_k1_rows_after_2020_10_15() -> None:
    """The stored base tables and K1's stored rows give the same age histogram (needs both)."""
    from e00799_world import tables_dir

    root = e00799_gate.experiment_dir(settings=SETTINGS)
    base = sorted((tables_dir(root=root) / e00799_d1_step0.BASE_FOLDER).glob("*.parquet"))
    k1 = sorted((tables_dir(root=root) / "rows_09utc").glob("*.parquet"))
    if not base or not k1:
        pytest.skip("the step-0 base tables or K1's rows are not built in the data folder")
    columns = ["series_id", "time", "local_date", "day_lag_time"]
    step0 = pl.concat([pl.read_parquet(path, columns=columns) for path in base])
    stored = pl.concat([pl.read_parquet(path, columns=columns) for path in k1])
    ours, theirs = age_histogram(frame=step0), age_histogram(frame=stored)
    # ND has no gap, so step 0 reads ages of 1 and 2 days only; INDO's gaps give K1 a longer tail.
    assert set(ours) == {1, 2}
    for age in (1, 2):
        assert ours[age] == pytest.approx(theirs[age], abs=0.01)
    assert sum(share for age, share in theirs.items() if age > 2) < 0.01


def test_the_daily_solar_capacity_agrees_with_the_origin_rule_of_793_except_on_update_days() -> (
    None
):
    """The start-of-day value of step 0 equals `origins_09utc.solar_capacity_mw` on most days.

    The two readings differ only on a day the archive publishes a new capacity between the start of
    the day and the 09:00 UTC origin, so the mean absolute difference is small and the largest one
    is the size of one update (needs 793's raw files and built tables).
    """
    from e00799_d1_sources import capacity_series, read_half_hours, restated_capacity
    from e00799_d1_weather import FIRST_DEMAND_DAY
    from e00799_world import source_dir, tables_dir

    source = source_dir(settings=SETTINGS)
    origins_path = source / "tables" / "origins_09utc.parquet"
    issues_path = tables_dir(root=e00799_gate.experiment_dir(settings=SETTINGS)) / (
        "embedded_issues.parquet"
    )
    raw = source / "inputs" / "neso_historic_demand" / "_year_cache" / "2016.parquet"
    if not (origins_path.exists() and issues_path.exists() and raw.exists()):
        pytest.skip("experiment 793's origins, raw files, or the embedded issues are not built")
    origins = pl.read_parquet(origins_path, columns=["local_date", "solar_capacity_mw"])
    last_day = origins["local_date"].max()
    assert isinstance(last_day, date)
    half_hours = read_half_hours(source=source, first_day=date(2014, 12, 1), last_day=last_day)
    restated = restated_capacity(
        half_hours=half_hours.filter(pl.col("settlement_date") >= FIRST_DEMAND_DAY)
    )
    series, _ = capacity_series(restated=restated, issues=pl.read_parquet(issues_path))
    joined = (
        series.filter(pl.col("capacity_source") == "archive")
        .join(origins, on="local_date")
        .drop_nulls()
        .with_columns(
            difference=(pl.col("solar_capacity_gw") * 1000.0 - pl.col("solar_capacity_mw")).abs()
        )
    )
    assert joined.height > 1000
    stats = joined.select(
        mean=pl.col("difference").mean(), within_10_mw=(pl.col("difference") < 10.0).mean()
    ).row(0, named=True)
    assert stats["mean"] < 20.0
    assert stats["within_10_mw"] > 0.9
    assert top(joined, "difference") < 3000.0


def test_the_overlap_comparison_covers_every_archive_day_and_names_the_largest_gap() -> None:
    """The comparison holds one entry per overlap day, with the mean and largest gap in MW."""
    from e00799_d1_sources import overlap_comparison

    days = [date(2019, 6, 17) + timedelta(days=n) for n in range(6)]
    joined = pl.DataFrame(
        {
            "local_date": days,
            "solar_capacity_mw": [10.0] * 6,
            "wind_capacity_mw": [20.0] * 6,
            "solar_capacity_mw_archive": [None, None, 11.0, 11.0, 14.0, 11.0],
            "wind_capacity_mw_archive": [None, None, 20.0, 20.0, 20.0, 20.0],
        }
    )
    result = overlap_comparison(joined=joined, first_archive_day=date(2019, 6, 19))
    assert result["days"] == 4
    assert len(result["every_day"]) == 4
    assert result["solar"]["largest_abs_difference_mw"] == pytest.approx(4.0)
    assert result["solar"]["largest_on"] == "2019-06-21"
    assert result["solar"]["mean_abs_difference_mw"] == pytest.approx(1.75)
    assert result["wind"]["largest_abs_difference_mw"] == 0.0


def test_a_smoke_run_reads_its_own_step_0_tables_once_it_has_built_them(tmp_path: Path) -> None:
    """The build reads the world's tables and the fitting reads the build's."""
    settings = SETTINGS
    real = e00799_gate.experiment_dir(settings=settings)
    vintages = "vintages.parquet"
    base = e00799_d1_step0.BASE_COMPLETE
    assert e00799_d1_step0.data_root(settings=settings, root=tmp_path, holds=vintages) == real
    (tmp_path / "tables").mkdir()
    (tmp_path / "tables" / vintages).write_bytes(b"")
    assert e00799_d1_step0.data_root(settings=settings, root=tmp_path, holds=vintages) == tmp_path
    assert e00799_d1_step0.data_root(settings=settings, root=tmp_path, holds=base) == real
    (tmp_path / "tables" / e00799_d1_step0.BASE_FOLDER).mkdir()
    (tmp_path / "tables" / "step0_base" / "2015.parquet").write_bytes(b"")
    assert e00799_d1_step0.data_root(settings=settings, root=tmp_path, holds=base) == real
    with pytest.raises(FileNotFoundError, match=r"complete\.json"):
        e00799_d1_step0.read_base(tables=tmp_path / "tables", cutoff=date(2021, 1, 1))
    (tmp_path / "tables" / base).write_text("{}")
    assert e00799_d1_step0.data_root(settings=settings, root=tmp_path, holds=base) == tmp_path


def test_a_base_built_by_other_code_is_refused(tmp_path: Path) -> None:
    """`complete.json` records the hashes of the build scripts, and `read_base` compares them."""
    tables = tmp_path / "tables"
    (tables / e00799_d1_step0.BASE_FOLDER).mkdir(parents=True)
    marker = tables / e00799_d1_step0.BASE_COMPLETE
    marker.write_text(json.dumps({"last_day": "2026-05-31"}))
    with pytest.raises(RuntimeError, match="built by other code"):
        e00799_d1_step0.read_base(tables=tables, cutoff=date(2021, 1, 1))
    stale = e00799_d1_step0.build_hashes() | {"e00799_d1_sources.py": "0" * 64}
    marker.write_text(json.dumps({"last_day": "2026-05-31", "build_hashes": stale}))
    with pytest.raises(RuntimeError, match=r"e00799_d1_sources\.py"):
        e00799_d1_step0.read_base(tables=tables, cutoff=date(2021, 1, 1))
    assert set(e00799_d1_step0.build_hashes()) == set(e00799_d1_step0.BUILD_MODULES)


def test_the_last_built_day_is_the_local_day_before_the_first_sealed_month() -> None:
    """In British Summer Time the sealed instant is 23:00 UTC of the day before, not a local day."""
    assert e00799_d1_step0.last_built_day(settings=SETTINGS) == date(2026, 5, 31)


def test_a_day_that_only_the_placebo_loses_is_counted_as_a_clock_change_day() -> None:
    """A donor day of another length leaves the placebo a null hour that `K1-P` does not have."""
    day = date(2021, 3, 28)
    other = date(2021, 3, 29)

    def frame(*, null_on: date | None) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "series_id": ["GB", "GB", "GB"],
                "local_date": [day, day, other],
                "target_mw": [1.0, 2.0, 3.0],
                "feature": [None if null_on == day else 1.0, 1.0, 1.0],
            }
        )

    frames = {"era5": frame(null_on=None), "placebo": frame(null_on=day)}
    assert e00799_d1_step0.clock_change_days_dropped(frames=frames, columns=("feature",)) == 1
    flagged = e00799_d1_step0.flag_usable_days(frames=frames, columns=("feature",))
    assert flagged["era5"][USABLE_DAY].to_list() == [False, False, True]
    both_null = {"era5": frame(null_on=day), "placebo": frame(null_on=day)}
    assert e00799_d1_step0.clock_change_days_dropped(frames=both_null, columns=("feature",)) == 0


def test_the_shift_of_later_rows_from_the_kept_standardiser_is_in_kept_standard_deviations() -> (
    None
):
    """The ENS rows' own mean and standard deviation are recorded beside the kept ones."""
    train = pl.DataFrame({"x": [10.0, 12.0, 14.0], "y": [0.0, 1.0, 2.0]})
    kept = {"x": (8.0, 2.0), "y": (1.0, 1.0)}
    shift = e00799_d1_step0.kept_column_shift(train=train, kept=kept, columns=("x", "y"))
    assert shift["x"]["rows_mean"] == pytest.approx(12.0)
    assert shift["x"]["rows_std"] == pytest.approx(2.0)
    assert shift["x"]["shift_in_kept_std"] == pytest.approx(2.0)
    assert shift["y"]["shift_in_kept_std"] == pytest.approx(0.0)
    assert e00799_d1_step0.kept_column_shift(train=train, kept=kept, columns=()) == {}
    with pytest.raises(ValueError, match="NaN or an infinite"):
        e00799_d1_step0.kept_column_shift(
            train=train.with_columns(x=pl.lit(float("nan"))), kept=kept, columns=("x",)
        )


def test_the_overlap_statistics_find_a_shift_a_label_error_and_a_unit_error() -> None:
    """A table that is the ENS value plus 2 has mean error +2; a 4x unit shows in the ratio."""
    import e00799_d1_checks as checks

    hours = [datetime(2021, 6, 1) + timedelta(hours=n) for n in range(48)]
    ghi = [
        max(0.0, 800.0 * np.sin(np.pi * ((h.hour - 4) / 16))) if 4 <= h.hour <= 20 else 0.0
        for h in hours
    ]
    column = checks.GHI_COLUMN
    joined = pl.DataFrame(
        {"time": hours, column: ghi, f"{column}_table": [4.0 * value for value in ghi]}
    )
    result = checks.overlap_statistics(joined=joined, columns=[column])[column]
    assert result["rows"] == 48
    assert result["cams_to_ens_ratio_daylight"] == pytest.approx(4.0)
    assert result["correlation"] == pytest.approx(1.0)
    assert set(result["mean_error_by_hour_utc"]) == set(range(24))
    assert result["mean_error_by_hour_utc"][4] == pytest.approx(0.0)
    plus_two = joined.with_columns(**{f"{column}_table": pl.col(column) + 2.0})
    shifted = checks.overlap_statistics(joined=plus_two, columns=[column])[column]
    assert shifted["mean_error"] == pytest.approx(2.0)
    assert shifted["mean_abs_error"] == pytest.approx(2.0)


def test_the_finite_share_counts_null_nan_and_infinite_cells_as_missing() -> None:
    """A column with one null, one NaN, one infinity and one value out of four has share 0.25."""
    import e00799_d1_checks as checks

    frame = pl.DataFrame({"a": [None, float("nan"), float("inf"), 1.0], "b": [1.0, 2.0, 3.0, 4.0]})
    assert checks.finite_share(frame=frame, columns=["a", "b"]) == {"a": 0.25, "b": 1.0}
    assert checks.finite_share(frame=frame.clear(), columns=["a"]) == {"a": 0.0}


def test_the_capacity_step_is_scaled_only_above_5_percent() -> None:
    """The restated series is scaled to meet the archive when its step there exceeds 5%."""
    days = [date(2019, 6, 1) + timedelta(days=n) for n in range(40)]
    issues = pl.DataFrame(
        {
            "issue_time": [datetime(2019, 6, 18, 11)],
            "solar_capacity_mw": [13000.0],
            "wind_capacity_mw": [6600.0],
        }
    )

    def restated(*, solar: float, wind: float) -> pl.DataFrame:
        return pl.DataFrame(
            {"local_date": days, "solar_capacity_mw": [solar] * 40, "wind_capacity_mw": [wind] * 40}
        )

    series, report = capacity_series(restated=restated(solar=10000.0, wind=6500.0), issues=issues)
    assert report["first_archive_day"] == "2019-06-19"
    assert report["solar"]["scale_applied"] == pytest.approx(1.3)  # a 30% step is scaled away
    assert report["wind"]["scale_applied"] == 1.0  # a 1.5% step is left alone
    assert abs(report["wind"]["step"]) < CAPACITY_STEP_LIMIT
    before = series.filter(pl.col("local_date") < date(2019, 6, 19))
    assert before["solar_capacity_gw"].unique().to_list() == pytest.approx([13.0])
    assert before["wind_capacity_gw"].unique().to_list() == pytest.approx([6.5])
    after = series.filter(pl.col("local_date") >= date(2019, 6, 19))
    assert after["solar_capacity_gw"].unique().to_list() == pytest.approx([13.0])
    assert set(after["capacity_source"]) == {"archive"}
    assert set(before["capacity_source"]) == {"restated"}


# --- The chain: target scale, standardiser, and the three steps ---------------------------------


def synthetic_ens(*, layout_columns: list[str]) -> pl.DataFrame:
    """Return ENS-like rows of the 15 series, 2020-10-15 to 2021-03-31, with every layout column."""
    hours = pl.datetime_range(
        datetime(2020, 10, 15), datetime(2021, 3, 31, 23), interval="1h", eager=True
    ).cast(pl.Datetime("us"))
    rng = np.random.default_rng(1)
    rows = pl.DataFrame({"time": hours}).join(pl.DataFrame({"series_id": SERIES}), how="cross")
    n = rows.height
    return rows.with_columns(
        **local_columns(settings=COUNTRY, time=pl.col("time")),
        target_mw=pl.Series(rng.normal(1000, 100, n)),
        day_lag_mw=pl.Series(rng.normal(1000, 100, n)),
        week_lag_mw=pl.Series(rng.normal(1000, 100, n)),
        day_lag_time=pl.col("time") - pl.duration(days=1),
        week_lag_time=pl.col("time") - pl.duration(days=7),
        **{name: pl.Series(rng.normal(0, 1, n)) for name in layout_columns},
    )


def synthetic_step0_frame(*, ens: pl.DataFrame, layout_columns: list[str]) -> Step0Rows:
    """Return step-0 frames over 2020-10-15 to 2021-02-21 whose targets sit 500 above the ENS'."""
    rng = np.random.default_rng(2)
    hours = pl.datetime_range(
        datetime(2020, 10, 15), datetime(2021, 2, 21, 23), interval="1h", eager=True
    ).cast(pl.Datetime("us"))
    rows = pl.DataFrame({"time": hours}).join(pl.DataFrame({"series_id": SERIES}), how="cross")
    n = rows.height
    frame = rows.with_columns(
        **local_columns(settings=COUNTRY, time=pl.col("time")),
        target_mw=pl.Series(rng.normal(1500, 100, n)),
        day_lag_mw=pl.Series(rng.normal(1500, 100, n)),
        week_lag_mw=pl.Series(rng.normal(1500, 100, n)),
        day_lag_time=pl.col("time") - pl.duration(days=1),
        week_lag_time=pl.col("time") - pl.duration(days=7),
        **{name: pl.Series(rng.normal(5, 2, n)) for name in layout_columns},
    ).with_columns(**{WEATHER_TIME: pl.col("time"), USABLE_DAY: pl.lit(value=True)})
    donors = DonorYears(full=(2016, 2017), permutation={2016: 2017, 2017: 2016}, partial={})
    return Step0Rows(
        frames={"era5": frame, "placebo": frame},
        donors=donors,
        cutoff=date(2021, 2, 22),
        clock_change_days=0,
    )


def test_the_chain_fits_the_target_scale_on_ens_rows_and_keeps_the_standardiser_of_step_0() -> None:
    """Step 0 uses the ENS rows' target scale and fixes the standardiser of its columns."""
    torch = pytest.importorskip("torch")
    e00799_d1_chain = pytest.importorskip("e00799_d1_chain")
    month = "2021-03"
    pre = step0_layout(settings=SETTINGS, arm=P, step=STEPS_PRETRAINED[0])
    full = step0_layout(settings=SETTINGS, arm=P, step=STEPS_PRETRAINED[1])
    columns = [*full.features]
    ens = synthetic_ens(layout_columns=columns)
    step0 = synthetic_step0_frame(ens=ens, layout_columns=columns)
    fitted = e00799_d1_chain.fit_chain(
        settings=SETTINGS,
        arm=P,
        month=month,
        seed=0,
        device="cpu",
        ens=ens,
        step0=step0,
        max_epochs=1,
        limit_days=20,
    )
    scale_rows, _ = select_rows(
        settings=SETTINGS, frame=ens, step=STEPS_PRETRAINED[1], month=month, layout=full
    )
    expected_mean = scale_rows.group_by("series_id").agg(pl.col("target_mw").mean())
    got = dict(zip(fitted.scale.series_ids, fitted.scale.mean_mw, strict=True))
    for series, mean in expected_mean.iter_rows():
        assert got[series] == pytest.approx(mean)
        assert abs(got[series] - 1000) < 100  # the ENS targets' mean, not step 0's 1500
    assert fitted.scale_rows == scale_rows.height
    # The weather columns keep step 0's statistics (mean about 5), not the ENS rows' (0).
    for column in pre.weather:
        assert fitted.standardiser[column][0] == pytest.approx(5, abs=0.5)
    mixer = full.mixer[0]
    assert fitted.standardiser[mixer][0] == pytest.approx(0, abs=0.5)
    assert [result.step for result in fitted.results] == ["pretrain", "ens", "finetune"]
    assert fitted.counts["pretrain_train_rows"] > 0
    assert fitted.model.pretraining is False
    assert fitted.step0["source"] == "era5"
    assert fitted.step0["cutoff"] == "2021-02-22"
    assert torch.get_num_threads() >= 1


# --- The scorer ---------------------------------------------------------------------------------


def contrast_dict(*, estimate: float, lower: float, upper: float) -> dict[str, Any]:
    """Return a contrast whose bootstrap and t intervals are the same."""
    return {
        "estimate": estimate,
        "bootstrap_lower": lower,
        "bootstrap_upper": upper,
        "t_lower": lower,
        "t_upper": upper,
    }


def verdict_for(**contrasts: dict[str, Any] | None) -> dict[str, Any]:
    """Call `attribution_verdict` with default contrasts that a test overrides."""
    defaults: dict[str, dict[str, Any] | None] = {
        "c5": contrast_dict(estimate=-40.0, lower=-70.0, upper=-10.0),
        "d_c2": contrast_dict(estimate=-35.0, lower=-60.0, upper=-8.0),
        "d_c3": contrast_dict(estimate=-100.0, lower=-150.0, upper=-50.0),
        "placebo_minus_k1": contrast_dict(estimate=100.0, lower=40.0, upper=160.0),
        "d_c4": contrast_dict(estimate=-5.0, lower=-30.0, upper=20.0),
    }
    merged = defaults | contrasts
    c5, d_c2, d_c4 = merged["c5"], merged["d_c2"], merged["d_c4"]
    assert c5 is not None
    assert d_c2 is not None
    assert d_c4 is not None
    return e00799_d1_score.attribution_verdict(
        c5=c5,
        d_c2=d_c2,
        d_c3=merged["d_c3"],
        placebo_minus_k1=merged["placebo_minus_k1"],
        d_c4=d_c4,
    )


def test_the_attribution_verdict_has_six_outcomes_checked_in_order() -> None:
    """Outcomes 1 to 6 of the plan, with the wider of the two intervals read on every contrast."""
    assert verdict_for()["outcome"] == 2  # the placebo's lower bound above zero: not attributed
    one = verdict_for(placebo_minus_k1=contrast_dict(estimate=-5.0, lower=-30.0, upper=20.0))
    assert one["outcome"] == 1
    assert one["label"] == "supported through the weather"
    no_placebo = verdict_for(d_c3=None, placebo_minus_k1=None)
    assert no_placebo["outcome"] == 2
    three = verdict_for(
        c5=contrast_dict(estimate=-12.0, lower=-30.0, upper=-3.0),
        d_c2=contrast_dict(estimate=-2.0, lower=-10.0, upper=6.0),
    )
    assert three["outcome"] == 3
    assert three["under_trained"] is False
    assert (
        verdict_for(
            c5=contrast_dict(estimate=-12.0, lower=-30.0, upper=-3.0),
            d_c2=contrast_dict(estimate=-2.0, lower=-10.0, upper=6.0),
            d_c4=contrast_dict(estimate=-30.0, lower=-50.0, upper=-10.0),
        )["under_trained"]
        is True
    )
    four = verdict_for(
        c5=contrast_dict(estimate=-8.0, lower=-12.0, upper=-3.0),
        d_c2=contrast_dict(estimate=-30.0, lower=-50.0, upper=-10.0),
    )
    assert four["outcome"] == 4
    five = verdict_for(c5=contrast_dict(estimate=8.0, lower=-5.0, upper=21.0))
    assert five["outcome"] == 5
    six = verdict_for(c5=contrast_dict(estimate=-30.0, lower=-80.0, upper=20.0))
    assert six["outcome"] == 6


def test_c5_uses_the_wider_of_the_two_intervals_on_both_sides() -> None:
    """A t interval that is wider below moves outcome 5 to outcome 6, as for the other contrasts."""
    c5 = contrast_dict(estimate=8.0, lower=-5.0, upper=21.0) | {"t_lower": -40.0}
    assert verdict_for(c5=c5)["outcome"] == 6
    sign_disagreement = contrast_dict(estimate=-30.0, lower=-80.0, upper=-10.0) | {"t_upper": 5.0}
    assert verdict_for(c5=sign_disagreement)["outcome"] == 6


def test_a_chain_with_a_done_file_counts_as_finished_whatever_its_fingerprint(
    tmp_path: Path,
) -> None:
    """The scorer's foreign-chain refusal has already screened the fingerprints."""
    folder = e00799_gate.chain_dir(root=tmp_path, arm="k1-p", month="2025-07", seed=0)
    folder.mkdir(parents=True)
    assert not e00799_d1_score.chain_done(folder=folder)
    (folder / "done.json").write_text(json.dumps({"fingerprint": "an-older-fingerprint"}))
    assert e00799_d1_score.chain_done(folder=folder)
    assert not e00799_gate.chain_finished(folder=folder)  # the strict check still refuses it
    assert e00799_gate.foreign_chains(root=tmp_path) == {
        "chains/k1-p/2025-07/s0": "an-older-fingerprint"
    }
    assert (
        e00799_gate.foreign_chains(root=tmp_path, accepted=frozenset({"an-older-fingerprint"}))
        == {}
    )


def test_the_screen_stops_a_futile_arm_only() -> None:
    """The gate advances unless K1-P is more than 5% worse, or more than 5% of chains failed."""
    assert screen_gate(p_mae_mw=700.0, reference_mae_mw=752.0, failed_chains=0, total_chains=12)[
        "advance"
    ]
    assert screen_gate(p_mae_mw=789.0, reference_mae_mw=752.0, failed_chains=0, total_chains=12)[
        "advance"
    ]
    worse = screen_gate(p_mae_mw=790.0, reference_mae_mw=752.0, failed_chains=0, total_chains=12)
    assert not worse["advance"]
    failed = screen_gate(p_mae_mw=700.0, reference_mae_mw=752.0, failed_chains=1, total_chains=12)
    assert not failed["advance"]
    assert len(failed["reasons"]) == 1


def test_the_control_check_passes_within_25_mw_of_the_stored_mean_and_range() -> None:
    """The 3-seed mean must be within 25 MW, and every seed in the stored range widened by 25 MW."""
    stored = {0: 750.0, 1: 760.0, 2: 770.0}
    assert control_check_rule(stored=stored, rerun={0: 752.0, 1: 758.0, 2: 772.0})["passed"]
    assert not control_check_rule(stored=stored, rerun={0: 800.0, 1: 800.0, 2: 800.0})["passed"]
    one_out = control_check_rule(stored=stored, rerun={0: 700.0, 1: 770.0, 2: 790.0})
    assert one_out["seed_inside_range"][0] is False
    assert not one_out["passed"]
    assert abs(one_out["difference_mw"]) <= 25  # the mean passes and the seed does not
    just_in = control_check_rule(stored=stored, rerun={0: 726.0, 1: 770.0, 2: 794.0})
    assert just_in["passed"]


def test_the_comparator_is_k1_if_the_control_check_passed_and_the_rerun_if_not(
    tmp_path: Path,
) -> None:
    """Contrasts read the stored K1 chains unless the control check failed."""
    (tmp_path / "scores").mkdir()
    with pytest.raises(FileNotFoundError):
        comparator_arm(root=tmp_path)
    path = tmp_path / "scores" / "d1_control_check.json"
    path.write_text(json.dumps({"passed": True}))
    assert comparator_arm(root=tmp_path) == "k1"
    path.write_text(json.dumps({"passed": False}))
    assert comparator_arm(root=tmp_path) == RERUN_ARM


# --- The launcher and the gate -----------------------------------------------------------------


def run_launcher(*, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, arguments: list[str]) -> int:
    """Run `e00799_launch.main` with a recorded gate and return its exit code."""
    monkeypatch.setattr(e00799_launch, "gate_or_smoke", lambda **_: tmp_path)
    monkeypatch.setattr(sys, "argv", ["e00799_launch.py", *arguments])
    with pytest.raises(SystemExit) as raised:
        e00799_launch.main()
    code = raised.value.code
    assert isinstance(code, int)
    return code


@pytest.mark.parametrize("phase", ["D1smoke", "D1a", "D1b", "D1d", "D1e"])
def test_the_launcher_refuses_with_exit_code_10_when_the_weather_tables_are_absent(
    phase: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A phase that reads the GB ERA5 and CAMS tables refuses before any chain starts."""
    monkeypatch.setattr(
        e00799_launch, "weather_tables_problem", lambda: "the GB ERA5 and CAMS tables are missing"
    )
    arguments = [phase, "--gpu-share-gb", "6", "--device", "cpu"]
    if phase == "D1smoke":
        arguments.append("--smoke")
    code = run_launcher(monkeypatch=monkeypatch, tmp_path=tmp_path, arguments=arguments)
    assert code == EXIT_WEATHER_TABLES_ABSENT == 10
    assert code not in {e00799_gate.EXIT_GATE, e00799_gate.EXIT_PHASE_REFUSED}


def test_a_stage_that_needs_no_weather_table_is_not_refused_for_its_absence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """D1c and the control check read only ENS rows, so they refuse for another reason, if any."""
    monkeypatch.setattr(e00799_launch, "weather_tables_problem", lambda: "missing")
    code = run_launcher(
        monkeypatch=monkeypatch,
        tmp_path=tmp_path,
        arguments=["D1c", "--gpu-share-gb", "6", "--device", "cpu"],
    )
    assert code == e00799_gate.EXIT_PHASE_REFUSED  # the look-ahead reports are missing in tmp_path


@pytest.mark.parametrize("phase", ["D1ctl", "D1rerun", "D1a", "D1b", "D1c", "D1d", "D1e"])
def test_every_new_stage_refuses_without_its_markers(
    phase: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every real D1 stage needs the three D1 markers, and an empty folder records none."""
    monkeypatch.setattr(e00799_gate, "experiment_dir", lambda *, settings: tmp_path)
    monkeypatch.setattr(sys, "argv", ["e00799_launch.py", phase, "--gpu-share-gb", "6"])
    with pytest.raises(SystemExit) as raised:
        e00799_launch.main()
    assert raised.value.code == EXIT_GATE
    assert set(e00799_gate.D1_MARKERS).isdisjoint(MARKERS)


def test_the_d1_prerequisites(tmp_path: Path) -> None:
    """D1a needs the control check, D1b the screen, D1d D1c, and D1e D1a."""
    root = tmp_path
    (root / "scores").mkdir()
    problem = e00799_launch.d1_prerequisite_problem
    assert problem(root=root, phase="D1ctl") is None
    assert problem(root=root, phase="D1c") is None
    assert "control check" in str(problem(root=root, phase="D1a"))
    assert "control check" in str(problem(root=root, phase="D1rerun"))
    (root / "scores" / "d1_control_check.json").write_text(json.dumps({"passed": True}))
    assert problem(root=root, phase="D1a") is None
    assert problem(root=root, phase="D1rerun") is not None
    (root / "scores" / "d1_control_check.json").write_text(json.dumps({"passed": False}))
    assert problem(root=root, phase="D1a") is not None
    assert problem(root=root, phase="D1rerun") is None
    done = e00799_launch.stage_done_path(root=root, phase="D1rerun")
    done.write_text("{}")
    assert problem(root=root, phase="D1a") is None
    assert "screen" in str(problem(root=root, phase="D1b"))
    (root / "scores" / "d1_screen.json").write_text(json.dumps({"advance": False}))
    assert "does not advance" in str(problem(root=root, phase="D1b"))
    (root / "scores" / "d1_screen.json").write_text(json.dumps({"advance": True}))
    assert problem(root=root, phase="D1b") is None
    assert "D1c" in str(problem(root=root, phase="D1d"))
    e00799_launch.stage_done_path(root=root, phase="D1c").write_text("{}")
    assert problem(root=root, phase="D1d") is None
    assert "D1a" in str(problem(root=root, phase="D1e"))
    e00799_launch.stage_done_path(root=root, phase="D1a").write_text("{}")
    assert problem(root=root, phase="D1e") is None


def test_the_chain_exits_with_code_10_and_records_no_failure_when_the_tables_are_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The weather-table refusal is not a chain failure, so no failure file is written."""
    pytest.importorskip("torch")
    e00799_d1_chain = pytest.importorskip("e00799_d1_chain")
    monkeypatch.setattr(e00799_d1_chain, "gate_or_smoke", lambda **_: tmp_path)
    monkeypatch.setattr(
        e00799_d1_chain, "weather_tables_problem", lambda: "the GB ERA5 and CAMS tables are missing"
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "e00799_d1_chain.py",
            "--arm",
            P_ARM,
            "--month",
            "2025-07",
            "--seed",
            "0",
            "--device",
            "cpu",
        ],
    )
    with pytest.raises(SystemExit) as raised:
        e00799_d1_chain.main()
    assert raised.value.code == 10
    assert not list(tmp_path.rglob("*.failure.json"))


def test_the_new_scripts_are_hashed_by_the_gate() -> None:
    """Every new `e00799_d1_*.py` file and both test files are among the hashed scripts."""
    hashes = script_hashes()
    for name in (
        "e00799_d1_calendar.py",
        "e00799_d1_sources.py",
        "e00799_d1_weather.py",
        "e00799_d1_step0.py",
        "e00799_d1_chain.py",
        "e00799_d1_score.py",
        "test_e00799_d1_step0.py",
    ):
        assert name in hashes
    assert {arm.name for arm in D1_ARMS}.isdisjoint({arm.name for arm in GB_799.arms})


# --- K1-Pw: the recency weight of step 0 ---------------------------------------------------------

PW = next(arm for arm in D1_ARMS if arm.name == PW_ARM)


def test_the_recency_weight_is_1_at_the_fold_s_first_day_and_floors_at_a_quarter() -> None:
    """The weight is 1 at age 0, about 0.993 at 7 days, 0.71 at 1 year, 0.5 at 2, 0.25 from 4."""
    assert recency_weight(age_days=0) == 1.0
    assert recency_weight(age_days=7) == pytest.approx(0.993, abs=0.001)
    assert recency_weight(age_days=365) == pytest.approx(0.707, abs=0.001)
    assert recency_weight(age_days=730) == pytest.approx(0.5)
    assert recency_weight(age_days=1460) == pytest.approx(0.25)
    assert recency_weight(age_days=4000) == 0.25
    ages = list(range(0, 3000, 37))
    weights = [recency_weight(age_days=age) for age in ages]
    assert weights == sorted(weights, reverse=True)
    expression = pl.DataFrame({"age": ages}).select(
        w=recency_weight_expr(age_days=pl.col("age")).cast(pl.Float64)
    )["w"]
    assert expression.to_list() == pytest.approx(weights)


def test_step_0_rows_of_k1_pw_carry_the_weight_of_their_age_and_k1_p_rows_carry_1(
    synthetic_step0: tuple[Step0Rows, pl.DataFrame],
) -> None:
    """The age counts from the fold's first day; the row counts of the two arms are equal."""
    step0, _ = synthetic_step0
    layout = step0_layout(settings=SETTINGS, arm=PW, step=STEPS_PRETRAINED[0])
    frame = step0.frames["era5"]
    plain = select_step0_rows(
        settings=SETTINGS, frame=frame, month=MONTH, cutoff=CUTOFF, layout=layout
    )
    weighted = select_step0_rows(
        settings=SETTINGS,
        frame=frame,
        month=MONTH,
        cutoff=CUTOFF,
        layout=layout,
        recency_weighted=True,
    )
    assert [part.height for part in plain] == [part.height for part in weighted]
    for part in plain:
        assert part["weight"].unique().to_list() == [1.0]
    for part in weighted:
        age = (pl.lit(date(2018, 7, 1)) - pl.col("local_date")).dt.total_days()
        assert part.select(ok=(pl.col("age_days") == age).all()).item()
        sample = part.select("age_days", "weight").unique().head(50)
        for row in sample.iter_rows(named=True):
            assert row["weight"] == pytest.approx(recency_weight(age_days=row["age_days"]), 1e-5)
    assert bottom(weighted[0], "weight") < 1.0
    assert top(weighted[0], "weight") <= 1.0


def test_the_weight_share_of_the_last_3_months_exceeds_their_unweighted_share() -> None:
    """Rows near the fold carry more weight under the recency weight; the share is printed."""
    days = [date(2018, 7, 1) - timedelta(days=n) for n in range(1, 1500, 5)]
    rows = pl.DataFrame({"local_date": days}).with_columns(
        **{WEATHER_TIME: pl.col("local_date").cast(pl.Datetime("us"))},
        age=(pl.lit(date(2018, 7, 1)) - pl.col("local_date")).dt.total_days(),
    )
    flat = rows.with_columns(weight=pl.lit(1.0))
    weighted = rows.with_columns(weight=recency_weight_expr(age_days=pl.col("age")))
    plain_share = weight_share_within_months(rows=flat, month=MONTH)
    recency_share = weight_share_within_months(rows=weighted, month=MONTH)
    assert plain_share == pytest.approx(
        rows.filter(pl.col("age") <= 92).height / rows.height, abs=0.01
    )
    assert recency_share > plain_share
    assert (
        weight_share_within_months(rows=rows.clear().with_columns(weight=pl.lit(1.0)), month=MONTH)
        == 0.0
    )


def test_only_step_0_of_a_recency_weighted_arm_has_a_weighted_held_loss() -> None:
    """Every other step of every arm, the fine-tune and the ENS step included, is unweighted."""
    for arm in D1_ARMS:
        for step in arm.steps:
            expected = arm.name in {PW_ARM, PW_3MONTH_ARM} and step.rows == STEP0_ROWS
            assert held_loss_weighted(arm=arm, step=step) is expected
    assert PW.step0_source == "era5"
    assert PW.recency_weighted
    assert not any(
        arm.recency_weighted for arm in D1_ARMS if arm.name not in {PW_ARM, PW_3MONTH_ARM}
    )


def test_the_chain_weights_the_held_loss_of_step_0_of_k1_pw_only() -> None:
    """`fit_chain` passes `weighted_held` to step 0 of `K1-Pw`, and to no step of `K1-P`."""
    pytest.importorskip("torch")
    e00799_d1_chain = pytest.importorskip("e00799_d1_chain")
    month = "2021-03"
    full = step0_layout(settings=SETTINGS, arm=P, step=STEPS_PRETRAINED[1])
    columns = [*full.features]
    ens = synthetic_ens(layout_columns=columns)
    step0 = synthetic_step0_frame(ens=ens, layout_columns=columns)
    seen: dict[str, list[bool]] = {}
    real = e00799_d1_chain.train_step

    def recording(arm_name: str) -> Any:
        def call(**kwargs: Any) -> Any:
            seen.setdefault(arm_name, []).append(kwargs["weighted_held"])
            return real(**kwargs)

        return call

    results = {}
    for arm in (PW, P):
        e00799_d1_chain.train_step = recording(arm.name)
        try:
            results[arm.name] = e00799_d1_chain.fit_chain(
                settings=SETTINGS,
                arm=arm,
                month=month,
                seed=0,
                device="cpu",
                ens=ens,
                step0=step0,
                max_epochs=1,
                limit_days=20,
            )
        finally:
            e00799_d1_chain.train_step = real
    assert seen[PW_ARM] == [True, False, False]
    assert seen[P_ARM] == [False, False, False]
    assert results[PW_ARM].step0["recency_weighted"] is True
    assert 0.0 < results[PW_ARM].step0["weight_share_within_3_months"] <= 1.0
    # Weighted and unweighted held-out losses differ on the same initial network, because the
    # weights of the held rows are not all equal.
    assert results[PW_ARM].results[0].initial_val != results[P_ARM].results[0].initial_val


def test_the_pw_stages_are_gated_on_the_screen_gain_and_planned_on_the_right_months(
    tmp_path: Path,
) -> None:
    """The full `K1-Pw` run and its 3-month variant need a screen with a gain of at least 15 MW."""
    screen = plan_jobs_d1(settings=SETTINGS, phase="D1pw")
    assert {job.arm for job in screen} == {PW_ARM}
    assert len(screen) == 12
    assert {job.month for job in screen} == set(COUNTRY.screen_months)
    full = plan_jobs_d1(settings=SETTINGS, phase="D1pwb")
    assert len(full) == 111
    assert {job.month for job in full}.isdisjoint(COUNTRY.screen_months)
    variant = plan_jobs_d1(settings=SETTINGS, phase="D1pwe")
    assert {job.arm for job in variant} == {PW_3MONTH_ARM}
    assert len(variant) == 12
    (tmp_path / "scores").mkdir()
    (tmp_path / "scores" / "d1_control_check.json").write_text(json.dumps({"passed": True}))
    for phase in ("D1pwb", "D1pwe"):
        assert "missing" in str(e00799_launch.d1_prerequisite_problem(root=tmp_path, phase=phase))
    screen_file = tmp_path / "scores" / "d1_pw_screen.json"
    screen_file.write_text(json.dumps({"advance": False}))
    for phase in ("D1pwb", "D1pwe"):
        assert "did not show a gain" in str(
            e00799_launch.d1_prerequisite_problem(root=tmp_path, phase=phase)
        )
    screen_file.write_text(json.dumps({"advance": True}))
    for phase in ("D1pwb", "D1pwe"):
        assert e00799_launch.d1_prerequisite_problem(root=tmp_path, phase=phase) is None
    assert e00799_launch.d1_prerequisite_problem(root=tmp_path, phase="D1pw") is None
    stop = {stage.name: stage.stop_line_gpu_hours for stage in D1_STAGES}
    assert (stop["D1pw"], stop["D1pwb"], stop["D1pwe"]) == (0.5, 5.0, 0.5)


def test_the_screen_advances_only_on_a_mean_gain_of_15_mw() -> None:
    """A gain of 15 MW on the mean of the 4 screen months lets the full run start."""
    months = ["2025-01", "2025-02", "2025-03", "2025-04"]
    gain = e00799_d1_score.pw_screen_decision(
        differences=dict(zip(months, [-30.0, -20.0, -10.0, 0.0], strict=True))
    )
    assert gain["advance"] is True
    assert gain["months_negative"] == 3
    no_gain = e00799_d1_score.pw_screen_decision(
        differences=dict(zip(months, [-30.0, -20.0, 10.0, 5.0], strict=True))
    )
    assert no_gain["advance"] is False
    assert "did not favour recency weighting" in no_gain["wording"]
    assert "full run was not made" in no_gain["wording"]


def test_the_pw_wording_follows_the_bounds_of_the_amendment() -> None:
    """The four wordings of `K1-Pw` minus `K1-P`, and the descriptive one against `K1`."""
    wording = e00799_d1_score.pw_wording
    above = wording(result=contrast_dict(estimate=-30.0, lower=-45.0, upper=-15.0))
    assert "lowers the error by 30.0 MW" in above
    assert "above the 15 MW threshold" in above
    assert "below the 15 MW threshold" in wording(
        result=contrast_dict(estimate=-8.0, lower=-12.0, upper=-4.0)
    )
    none = wording(result=contrast_dict(estimate=-5.0, lower=-30.0, upper=20.0))
    assert none.startswith("no difference detectable at this sample size")
    assert "60 to 65 MW" in none
    assert "raises the error by 12.0 MW" in wording(
        result=contrast_dict(estimate=12.0, lower=4.0, upper=20.0)
    )
    against = e00799_d1_score.pw_against_k1_wording(
        result=contrast_dict(estimate=-40.0, lower=-70.0, upper=-10.0)
    )
    assert against == (
        "pre-training with recency weighting is 40.0 MW (95% interval -70.0 to -10.0) below K1"
    )


# --- K1-P-Ns: NESO's embedded solar forecast as an input ----------------------------------------


def test_k1_p_ns_adds_the_neso_solar_column_to_the_weather_block_of_every_step() -> None:
    """The column joins the weather block as in 802's `k1-ns`; no wind column is added."""
    arm = next(candidate for candidate in D1_ARMS if candidate.name == NS_ARM)
    assert arm.add_weather == (NESO_SOLAR_COLUMN,)
    assert arm.step0_source == "era5"
    assert arm.corrected_holidays
    for step in arm.steps:
        layout = step0_layout(settings=SETTINGS, arm=arm, step=step)
        assert layout.weather[-1] == NESO_SOLAR_COLUMN
        assert "embedded_wind_forecast_gw" not in layout.features
        plain = step0_layout(settings=SETTINGS, arm=P, step=step)
        assert len(layout.weather) == len(plain.weather) + 1
        assert NESO_SOLAR_COLUMN not in plain.features
    reference = e00799_d1_settings.NS_REFERENCE_ARM_SETTINGS
    assert reference.add_weather == arm.add_weather
    assert reference.name not in {candidate.name for candidate in D1_ARMS}


def test_step_0_of_k1_p_ns_holds_the_neso_column_at_its_ens_step_mean() -> None:
    """The column is 0 after standardising in step 0, and the ENS statistics are the kept ones."""
    torch = pytest.importorskip("torch")
    e00799_d1_chain = pytest.importorskip("e00799_d1_chain")
    arm = next(candidate for candidate in D1_ARMS if candidate.name == NS_ARM)
    month = "2021-03"
    full = step0_layout(settings=SETTINGS, arm=arm, step=STEPS_PRETRAINED[1])
    columns = [*full.features]
    ens = synthetic_ens(layout_columns=columns).with_columns(
        **{NESO_SOLAR_COLUMN: pl.col(NESO_SOLAR_COLUMN) * 3.0 + 7.0}
    )
    step0 = synthetic_step0_frame(ens=ens, layout_columns=columns)
    seen: list[Any] = []
    real = e00799_d1_chain.train_step

    def recording(**kwargs: Any) -> Any:
        seen.append(kwargs["train"].x.clone())
        return real(**kwargs)

    e00799_d1_chain.train_step = recording
    try:
        fitted = e00799_d1_chain.fit_chain(
            settings=SETTINGS,
            arm=arm,
            month=month,
            seed=0,
            device="cpu",
            ens=ens,
            step0=step0,
            max_epochs=1,
            limit_days=20,
        )
    finally:
        e00799_d1_chain.train_step = real
    position = full.features.index(NESO_SOLAR_COLUMN)
    mean, std = fitted.standardiser[NESO_SOLAR_COLUMN]
    assert mean == pytest.approx(7.0, abs=0.5)
    assert std == pytest.approx(3.0, abs=0.5)
    assert float(seen[0][:, position].abs().max()) < 1e-3  # step 0: the constant, 0 standardised
    assert float(seen[1][:, position].abs().max()) > 0.5  # the ENS step: the real forecast
    assert fitted.step0["neso_solar_constant"] == pytest.approx(7.0, abs=0.5)
    assert torch.isfinite(seen[0]).all()


def test_the_ns_reference_check_names_every_missing_or_unaccepted_chain(tmp_path: Path) -> None:
    """802's `k1-ns` chains must all exist, record a fingerprint, and be accepted."""
    months = ["2025-01", "2025-02"]
    seeds = (0, 1)
    problems = e00799_d1_score.ns_reference_problems(
        ref_root=tmp_path, months=months, seeds=seeds, accepted=frozenset()
    )
    assert len(problems) == 4
    assert all("no done.json" in problem for problem in problems)
    for month in months:
        for seed in seeds:
            folder = e00799_gate.chain_dir(root=tmp_path, arm="k1-ns", month=month, seed=seed)
            folder.mkdir(parents=True)
            fingerprint = {} if (month, seed) == ("2025-02", 1) else {"fingerprint": "abc"}
            (folder / "done.json").write_text(json.dumps(fingerprint))
    problems = e00799_d1_score.ns_reference_problems(
        ref_root=tmp_path, months=months, seeds=seeds, accepted=frozenset()
    )
    assert len(problems) == 4
    assert sum("records no fingerprint" in problem for problem in problems) == 1
    assert sum("is not accepted" in problem for problem in problems) == 3
    problems = e00799_d1_score.ns_reference_problems(
        ref_root=tmp_path, months=months, seeds=seeds, accepted=frozenset({"abc"})
    )
    assert problems == ["k1-ns 2025-02 s1: done.json records no fingerprint"]


def test_the_ns_stages_are_planned_on_the_screen_and_the_rest_and_gated(tmp_path: Path) -> None:
    """D1ns is 12 chains with stop 0.5; D1nsb is the other 37 months and needs D1ns finished."""
    screen = plan_jobs_d1(settings=SETTINGS, phase="D1ns")
    rest = plan_jobs_d1(settings=SETTINGS, phase="D1nsb")
    assert {job.arm for job in screen + rest} == {NS_ARM}
    assert (len(screen), len(rest)) == (12, 111)
    stages = {stage.name: stage for stage in D1_STAGES}
    assert stages["D1ns"].stop_line_gpu_hours == 0.5
    assert stages["D1nsb"].stop_line_gpu_hours == 5.0
    assert e00799_d1_settings.D1_STOP_LINE_COUNTS["D1nsb"] == ("D1ns", "D1nsb")
    (tmp_path / "scores").mkdir()
    (tmp_path / "scores" / "d1_control_check.json").write_text(json.dumps({"passed": True}))
    assert "D1ns is not finished" in str(
        e00799_launch.d1_prerequisite_problem(root=tmp_path, phase="D1nsb")
    )
    (tmp_path / "scores" / "d1_stage_D1ns_done.json").write_text("{}")
    assert e00799_launch.d1_prerequisite_problem(root=tmp_path, phase="D1nsb") is None
