# ruff: noqa: DTZ001, E402 - the tables hold naive UTC times; sys.path is set first
"""Tests of experiment 798's step-0 rows, layouts, knot rule, donor years, and look-ahead guard.

The row tests build ERA5-like weather and demand rows from numpy and need no data file. The
timestamp test and the real-fold test read experiment 778's and 789's tables and skip when they
are missing. The `torch` test skips where torch is missing, as in CI.
"""

import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00798_paths import add_to_sys_path

add_to_sys_path()

from e00778_gate import local_columns
from e00778_tables import history_column_names
from e00779_settings import STEP_ENS, STEP_FINETUNE
from e00779_world import DATETIME_COLUMNS, LEAD_COLUMN, Layout, before_sealed, ens_mean_columns
from e00798_settings import (
    ARMS_798,
    FIRST_DEMAND_DAY,
    FIRST_WEATHER_DAY,
    FRANCE_798,
    SOURCE_BY_ARM,
    STEP_ERA5_PRETRAIN,
    STEPS_BY_ARM,
    is_pretraining,
    knot_freeze_index,
    step0_cutoff,
)
from e00798_world import (
    CAMS_PATH,
    ENS_COLUMN_MAP,
    ERA5_PATH,
    PLAUSIBLE_RANGES,
    USABLE_DAY,
    WEATHER_TIME,
    DonorYears,
    Step0Rows,
    assemble_step0,
    assert_plausible,
    derange,
    donor_date,
    draw_donor_years,
    full_iso_years,
    history_frame,
    latest_times,
    local_midnight_utc,
    read_hourly_weather,
    select_rows_798,
    step0_layout,
    weather_columns,
    weeks_in_iso_year,
)

COUNTRY = FRANCE_798.country
ARM = {arm.name: arm for arm in ARMS_798}
COUNTRY_SHORT_WAVE = "downward_short_wave_radiation_flux_surface_mean"
MONTH = "2018-07"
DATA_PRESENT = ERA5_PATH.exists() and CAMS_PATH.exists()


def synthetic_weather(*, end: datetime, seed: int = 0) -> pl.DataFrame:
    """Return hourly weather for every series from the first ERA5 day to `end`, with seasons."""
    rng = np.random.default_rng(seed)
    times = pl.datetime_range(
        datetime(2015, 1, 1), end - timedelta(hours=1), interval="1h", eager=True
    )
    day = times.dt.ordinal_day().to_numpy() / 365.25 * 2 * np.pi
    hour = times.dt.hour().to_numpy() / 24 * 2 * np.pi
    series = list(COUNTRY.series_ids)
    pieces = []
    for series_id in series:
        temperature = 11 - 9 * np.cos(day) - 3 * np.cos(hour) + rng.normal(0, 1, len(times))
        sun = np.clip(300 * (-np.cos(hour)) * (1 - 0.6 * np.cos(day)), 0, None)
        frame = pl.DataFrame({"series_id": series_id, "time": times}).with_columns(
            **{name: pl.Series(np.zeros(len(times))) for name in ens_mean_columns(country=COUNTRY)}
        )
        pieces.append(
            frame.with_columns(
                temperature_2m_mean=pl.Series(temperature),
                downward_short_wave_radiation_flux_surface_mean=pl.Series(sun),
            )
        )
    return pl.concat(pieces)


def synthetic_base(*, cutoff: date) -> pl.DataFrame:
    """Return demand rows for every series from the first demand day to the day before cutoff."""
    first = datetime.combine(FIRST_DEMAND_DAY, datetime.min.time()) - timedelta(hours=2)
    end = datetime.combine(cutoff, datetime.min.time())
    times = pl.datetime_range(first, end, interval="1h", eager=True)
    rng = np.random.default_rng(1)
    pieces = [
        pl.DataFrame({"series_id": series_id, "time": times}).with_columns(
            target_mw=pl.Series(1000 + rng.normal(0, 10, len(times))),
            actual_filled=pl.lit(value=False),
            day_lag_time=pl.col("time") - pl.duration(days=1),
            week_lag_time=pl.col("time") - pl.duration(days=7),
            day_lag_mw=pl.lit(990.0),
            week_lag_mw=pl.lit(995.0),
            **{column: pl.lit(0.0) for column in DATETIME_COLUMNS},
        )
        for series_id in COUNTRY.series_ids
    ]
    frame = pl.concat(pieces).with_columns(**local_columns(settings=COUNTRY, time=pl.col("time")))
    return frame.filter(
        (pl.col("local_date") >= FIRST_DEMAND_DAY) & (pl.col("local_date") < cutoff)
    ).sort("series_id", "time")


def build_synthetic(
    *, month: str, drop_hour: datetime | None = None
) -> tuple[Step0Rows, Layout, pl.DataFrame]:
    """Assemble both arms' step-0 frames on synthetic rows, optionally nulling one temperature."""
    cutoff = step0_cutoff(month=month)
    end = local_midnight_utc(country=COUNTRY, day=cutoff)
    weather = synthetic_weather(end=end)
    if drop_hour is not None:
        weather = weather.with_columns(
            temperature_2m_mean=pl.when(
                (pl.col("series_id") == "FR") & (pl.col("time") == drop_hour)
            )
            .then(None)
            .otherwise(pl.col("temperature_2m_mean"))
        )
    history = history_frame(
        country=COUNTRY,
        weather=weather,
        first_day=FIRST_WEATHER_DAY,
        last_day=cutoff - timedelta(days=1),
    )
    layout = step0_layout(settings=FRANCE_798, arm=ARM["p"], step=STEP_ERA5_PRETRAIN)
    rows = assemble_step0(
        settings=FRANCE_798,
        base=synthetic_base(cutoff=cutoff),
        weather=weather,
        history=history,
        month=month,
        layout=layout,
    )
    return rows, layout, history


# ---------------------------------------------------------------------------------------------
# Layouts, the knot rule, and the pre-training flag
# ---------------------------------------------------------------------------------------------


def test_layouts_per_step() -> None:
    """Step 0 has no mixer columns; the later steps and K1 and L carry spreads and the lead."""
    means = tuple(ens_mean_columns(country=COUNTRY))
    history = tuple(history_column_names(settings=COUNTRY))
    spreads = tuple(f"{variable}_spread" for variable in COUNTRY.ens_variables)
    assert len(means) == 9
    assert len(history) == 11
    assert len(DATETIME_COLUMNS) == 22
    for name in ("p", "placebo"):
        zero, ens, finetune = (
            step0_layout(settings=FRANCE_798, arm=ARM[name], step=step)
            for step in STEPS_BY_ARM[name]
        )
        assert zero.weather == means
        assert zero.history == history
        assert zero.datetime == DATETIME_COLUMNS
        assert zero.mixer == ()
        for layout in (ens, finetune):
            assert layout.weather == means
            assert layout.history == history
            assert layout.datetime == DATETIME_COLUMNS
            assert layout.mixer == (*spreads, LEAD_COLUMN)
    for name in ("k1", "l"):
        layouts = {
            step0_layout(settings=FRANCE_798, arm=ARM[name], step=step)
            for step in STEPS_BY_ARM[name]
        }
        assert len(layouts) == 1
        assert next(iter(layouts)).mixer == (*spreads, LEAD_COLUMN)
        assert next(iter(layouts)).weather == means


def test_recipes_follow_the_brief() -> None:
    """Step 0 has K1's pre-training rate and budget; L doubles the ENS epoch cap; K1 is 779's."""
    zero = STEP_ERA5_PRETRAIN
    assert (zero.lr, zero.max_epochs, zero.patience, zero.rows) == (5e-4, 60, 8, "era5")
    assert zero.fresh_mixer_lr is None
    assert not zero.frozen_encoders
    assert STEPS_BY_ARM["k1"] == (STEP_ENS, STEP_FINETUNE)
    assert STEPS_BY_ARM["l"][0].max_epochs == 120
    assert STEPS_BY_ARM["l"][0].patience == STEP_ENS.patience
    assert STEPS_BY_ARM["l"][1] == STEP_FINETUNE
    for name in ("p", "placebo"):
        _, ens, finetune = STEPS_BY_ARM[name]
        assert (ens.fresh_mixer_lr, ens.lr, ens.frozen_encoders) == (5e-4, 2e-4, True)
        assert (finetune.lr, finetune.frozen_encoders, finetune.half_life_days) == (
            2e-4,
            True,
            90.0,
        )
        assert (finetune.embargo_days, finetune.window_days) == (7, 730)


def test_knots_freeze_after_the_ens_step_and_pretraining_is_step_zero_only() -> None:
    """Old knots freeze at index 1 for P and the placebo, 0 for K1 and L; only step 0 pretrains."""
    assert {name: knot_freeze_index(steps=STEPS_BY_ARM[name]) for name in STEPS_BY_ARM} == {
        "k1": 0,
        "l": 0,
        "p": 1,
        "placebo": 1,
    }
    for name in ("p", "placebo"):
        assert [is_pretraining(step=step) for step in STEPS_BY_ARM[name]] == [True, False, False]
    for name in ("k1", "l"):
        assert not any(is_pretraining(step=step) for step in STEPS_BY_ARM[name])


def test_knot_buffers_follow_the_freeze_index() -> None:
    """In a real network every knot trains in step 0, and the old ones are a buffer after step 1."""
    pytest.importorskip("torch")
    from e00779_model import FranceK1, Widths

    layout = step0_layout(settings=FRANCE_798, arm=ARM["p"], step=STEP_ERA5_PRETRAIN)
    last = step0_layout(settings=FRANCE_798, arm=ARM["p"], step=STEPS_BY_ARM["p"][-1])
    model = FranceK1(n_series=13, n_knots=5, widths=Widths.of(layout=last))
    steps = STEPS_BY_ARM["p"]
    for index, step in enumerate(steps):
        model.pretraining = is_pretraining(step=step)
        model.use_widths(
            widths=Widths.of(layout=step0_layout(settings=FRANCE_798, arm=ARM["p"], step=step))
        )
        assert hasattr(model, "knots") == (index <= knot_freeze_index(steps=steps))
        assert model.pretraining == (index == 0)
        if index == knot_freeze_index(steps=steps):
            model.freeze_old_knots()
    assert layout.mixer == ()
    assert model.knots_old.shape[1] == 4
    assert not hasattr(model, "knots")


def test_every_k1_column_has_a_source() -> None:
    """Each weather mean has a mapped source, each history column is built, the rest is calendar."""
    assert set(ENS_COLUMN_MAP) == set(ens_mean_columns(country=COUNTRY))
    assert set(PLAUSIBLE_RANGES) == set(ENS_COLUMN_MAP)
    zero = step0_layout(settings=FRANCE_798, arm=ARM["p"], step=STEP_ERA5_PRETRAIN)
    sources = {*ENS_COLUMN_MAP, *history_column_names(settings=COUNTRY), *DATETIME_COLUMNS}
    assert set(zero.features) <= sources
    assert set(weather_columns(country=COUNTRY)) == {*zero.weather, *zero.history}
    assert {source.column for source in ENS_COLUMN_MAP.values()} == {
        "t2m_k",
        "d2m_k",
        "ghi_w_m2",
        "strd_w_m2",
        "u10_m_s",
        "v10_m_s",
        "tp_mm",
        "t925_k",
        "inversion_k",
    }
    ens_only = set(ens_mean_columns(country=COUNTRY)) - set(ENS_COLUMN_MAP)
    assert not ens_only


def test_a_kelvin_value_fails_the_plausibility_check() -> None:
    """A temperature left in kelvin is far outside its °C range."""
    good = pl.DataFrame(
        {name: [(low + high) / 2] for name, (low, high) in PLAUSIBLE_RANGES.items()}
    )
    assert_plausible(weather=good)
    with pytest.raises(ValueError, match="plausible"):
        assert_plausible(weather=good.with_columns(temperature_2m_mean=pl.lit(280.0)))


# ---------------------------------------------------------------------------------------------
# Step-0 rows
# ---------------------------------------------------------------------------------------------


def test_step0_cutoff_is_three_calendar_months_before_the_fold() -> None:
    """The cut-off is the first day of the month three months before the fold's month."""
    assert step0_cutoff(month="2024-07") == date(2024, 4, 1)
    assert step0_cutoff(month="2024-01") == date(2023, 10, 1)
    assert step0_cutoff(month="2026-06") == date(2026, 3, 1)


def test_step0_row_counts_are_equal_for_p_and_the_placebo() -> None:
    """A null temperature costs the same days in both arms, in every fold tested."""
    for month, hour in (
        ("2018-07", datetime(2016, 6, 10, 12)),
        ("2019-07", datetime(2017, 2, 3, 9)),
    ):
        rows, layout, _ = build_synthetic(month=month, drop_hour=hour)
        counts = {}
        for kind, frame in rows.frames.items():
            train, held = select_rows_798(
                settings=FRANCE_798,
                frame=frame,
                step=STEP_ERA5_PRETRAIN,
                month=month,
                layout=layout,
            )
            counts[kind] = (train.height, held.height)
        assert counts["era5"] == counts["placebo"], month
        assert counts["era5"][0] > 0
        unusable = {
            kind: frame.filter(~pl.col(USABLE_DAY)).height for kind, frame in rows.frames.items()
        }
        assert unusable["era5"] == unusable["placebo"] > 0


def test_step0_look_ahead_guard() -> None:
    """The latest weather hour and the latest demand hour of step 0 are before the cut-off."""
    month = "2018-07"
    rows, layout, _ = build_synthetic(month=month)
    cutoff = local_midnight_utc(country=COUNTRY, day=rows.cutoff)
    for frame in rows.frames.values():
        train, held = select_rows_798(
            settings=FRANCE_798, frame=frame, step=STEP_ERA5_PRETRAIN, month=month, layout=layout
        )
        weather_time, demand_time = latest_times(rows=pl.concat([train, held]))
        assert weather_time < cutoff
        assert demand_time < cutoff
        assert frame.select(pl.col("local_date").max() < rows.cutoff).item()
        assert train.select(pl.col("local_date").min() >= FIRST_DEMAND_DAY).item()


def test_history_columns_match_experiment_778_on_a_known_path() -> None:
    """A day with a constant 20 °C path has the constant smoothed value and cooling degree-hours."""
    country = COUNTRY
    times = pl.datetime_range(
        datetime(2015, 1, 1), datetime(2015, 2, 20), interval="1h", eager=True
    )
    frame = pl.concat(
        [
            pl.DataFrame({"series_id": series, "time": times}).with_columns(
                temperature_2m_mean=pl.lit(24.0),
                downward_short_wave_radiation_flux_surface_mean=pl.lit(100.0),
            )
            for series in country.series_ids
        ]
    )
    out = history_frame(
        country=country, weather=frame, first_day=date(2015, 2, 1), last_day=date(2015, 2, 3)
    )
    row = out.filter((pl.col("series_id") == "FR") & (pl.col("time") == datetime(2015, 2, 2, 12)))
    assert row["temperature_smoothed_12h"].item() == pytest.approx(24.0)
    assert row["cooling_degree_hours_24h"].item() == pytest.approx(48.0)
    assert row["heating_degree_hours_24h"].item() == pytest.approx(0.0)
    assert row["day_min_temperature"].item() == pytest.approx(24.0)
    assert row["day_mean_temperature_change"].item() == pytest.approx(0.0)
    assert row["short_wave_mean_24h"].item() == pytest.approx(100.0)
    assert out.height == 3 * 24 * len(country.series_ids)


# ---------------------------------------------------------------------------------------------
# The derangement of years
# ---------------------------------------------------------------------------------------------


def test_the_derangement_has_no_fixed_point_and_respects_the_cutoff() -> None:
    """In every fold no year keeps its own weather, and every donor day is before the cut-off."""
    warm_up = COUNTRY.history_warm_up_days
    for month in COUNTRY.dev_months:
        cutoff = step0_cutoff(month=month)
        donors = draw_donor_years(
            month=month,
            demand_first=FIRST_DEMAND_DAY,
            cutoff=cutoff,
            weather_first=FIRST_WEATHER_DAY,
            warm_up_days=warm_up,
        )
        assert all(year != donor for year, donor in donors.permutation.items())
        assert sorted(donors.permutation.values()) == sorted(donors.permutation)
        assert set(donors.partial.values()) <= set(donors.full)
        for year in donors.full:
            assert date.fromisocalendar(year, weeks_in_iso_year(year=year), 7) < cutoff
            assert date.fromisocalendar(year, 1, 1) - timedelta(days=warm_up) >= FIRST_WEATHER_DAY
        day = FIRST_DEMAND_DAY
        while day < cutoff:
            donor = donor_date(day=day, donors=donors)
            assert donor < cutoff
            assert donor.isocalendar().weekday == day.isocalendar().weekday
            assert donor.isocalendar().year == donors.donor(year=day.isocalendar().year)
            day += timedelta(days=7)


def test_the_draw_is_fixed_by_the_month() -> None:
    """The same month gives the same permutation; another month may differ."""
    args = {
        "demand_first": FIRST_DEMAND_DAY,
        "cutoff": date(2024, 4, 1),
        "weather_first": FIRST_WEATHER_DAY,
        "warm_up_days": 14,
    }
    first = draw_donor_years(month="2024-07", **args)
    assert first == draw_donor_years(month="2024-07", **args)
    assert first.as_json()["permutation"]
    assert first.full == (2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023)
    assert set(first.partial) == {2015, 2024}


def test_week_53_takes_week_52_of_a_donor_without_week_53() -> None:
    """2020-12-31 is in ISO week 53; a 52-week donor year gives its week 52, on the same weekday."""
    donors = DonorYears(full=(2019, 2020), permutation={2020: 2019, 2019: 2020}, partial={})
    assert weeks_in_iso_year(year=2020) == 53
    assert weeks_in_iso_year(year=2019) == 52
    assert donor_date(day=date(2020, 12, 31), donors=donors) == date.fromisocalendar(2019, 52, 4)
    assert donor_date(day=date(2019, 12, 23), donors=donors) == date.fromisocalendar(2020, 52, 1)
    assert full_iso_years(
        weather_first=date(2015, 1, 1), cutoff=date(2018, 4, 1), warm_up_days=14
    ) == [
        2016,
        2017,
    ]


def test_a_derangement_needs_two_years() -> None:
    """One year has no derangement, and larger sets have none with a fixed point."""
    import random

    with pytest.raises(ValueError, match="at least 2"):
        derange(years=[2016], rng=random.Random(0))
    for seed in range(20):
        mapping = derange(years=[1, 2, 3, 4, 5], rng=random.Random(seed))
        assert all(year != donor for year, donor in mapping.items())


def test_k1_and_l_take_779s_code_path() -> None:
    """K1 and L read 779's layouts and rows, freeze knots after step 0, and never pre-train."""
    from e00779_settings import FRANCE_779
    from e00779_world import layout_for

    k1_779 = FRANCE_779.arm(name="k1")
    for name in ("k1", "l"):
        assert SOURCE_BY_ARM[name] == "ens"
        assert knot_freeze_index(steps=STEPS_BY_ARM[name]) == 0
        for step in STEPS_BY_ARM[name]:
            assert not is_pretraining(step=step)
            assert step0_layout(settings=FRANCE_798, arm=ARM[name], step=step) == layout_for(
                settings=FRANCE_779, arm=k1_779, step=step
            )


def test_an_ens_step_selects_the_same_rows_as_779() -> None:
    """`select_rows_798` on an ENS step is experiment 779's `select_rows`, row for row."""
    from e00779_world import select_rows

    rows, layout, _ = build_synthetic(month=MONTH)
    frame = rows.frames["era5"].with_columns(
        actual_filled=pl.lit(value=False), **{column: pl.lit(1.0) for column in layout.features}
    )
    for step in STEPS_BY_ARM["k1"]:
        ours = select_rows_798(
            settings=FRANCE_798, frame=frame, step=step, month=MONTH, layout=layout
        )
        theirs = select_rows(
            settings=FRANCE_798, frame=frame, step=step, month=MONTH, layout=layout
        )
        for mine, other in zip(ours, theirs, strict=True):
            assert mine.equals(other)


def test_instantaneous_era5_hours_average_their_bounding_stamps(tmp_path: Path) -> None:
    """Hour `t` is the mean of stamps `t` and `t + 1 h`, and the cut-off stamp is never used."""
    stamps = pl.datetime_range(
        datetime(2018, 1, 1), datetime(2018, 1, 1, 6), interval="1h", eager=True
    ).dt.replace_time_zone("UTC")
    era5 = pl.DataFrame(
        {
            "series_id": "FR",
            "time": stamps,
            "expver_instant": ["0001"] * (len(stamps) - 1) + ["0005"],
        }
    ).with_columns(
        **{
            column: pl.Series(np.arange(len(stamps), dtype=float) * 2 + base)
            for column, base in (
                ("t2m_k", 280.0),
                ("d2m_k", 270.0),
                ("t925_k", 275.0),
                ("u10_m_s", 1.0),
                ("v10_m_s", 1.0),
                ("inversion_k", 1.0),
                ("strd_w_m2", 300.0),
                ("tp_mm", 0.1),
            )
        }
    )
    era5_path = tmp_path / "era5.parquet"
    cams_path = tmp_path / "cams.parquet"
    era5.write_parquet(era5_path)
    cams_times = pl.datetime_range(
        datetime(2018, 1, 1, 0, 15), datetime(2018, 1, 1, 6), interval="15m", eager=True
    ).dt.replace_time_zone("UTC")
    pl.DataFrame({"series_id": "FR", "time": cams_times, "ghi_w_m2": 100.0}).write_parquet(
        cams_path
    )
    end = datetime(2018, 1, 1, 4)
    weather = read_hourly_weather(
        country=COUNTRY, end=end, sealed=False, era5_path=era5_path, cams_path=cams_path
    ).filter(pl.col("series_id") == "FR")
    temperature = dict(weather.select("time", "temperature_2m_mean").iter_rows())
    # stamps t and t + 1 h hold 280 + 2i and 282 + 2i: their mean minus 273.15
    assert temperature[datetime(2018, 1, 1, 1)] == pytest.approx(281.0 + 2 - 273.15)
    assert temperature[datetime(2018, 1, 1, 2)] == pytest.approx(281.0 + 4 - 273.15)
    assert temperature[datetime(2018, 1, 1, 3)] is None
    assert weather["time"].max() == datetime(2018, 1, 1, 3)


def test_the_expver_filter_drops_provisional_rows_inside_the_read_window(tmp_path: Path) -> None:
    """An ERA5T row (`expver_instant` 0005) before `end` is dropped, so its two hours are null."""
    stamps = pl.datetime_range(
        datetime(2018, 1, 1), datetime(2018, 1, 1, 6), interval="1h", eager=True
    ).dt.replace_time_zone("UTC")
    expver = ["0001"] * len(stamps)
    expver[2] = "0005"
    bases = {
        "t2m_k": 280.0,
        "d2m_k": 270.0,
        "t925_k": 275.0,
        "u10_m_s": 1.0,
        "v10_m_s": 1.0,
        "inversion_k": 1.0,
        "strd_w_m2": 300.0,
        "tp_mm": 0.1,
    }
    era5 = pl.DataFrame({"series_id": "FR", "time": stamps, "expver_instant": expver}).with_columns(
        **{
            column: pl.Series(np.arange(len(stamps), dtype=float) * 2 + base)
            for column, base in bases.items()
        }
    )
    era5_path = tmp_path / "era5.parquet"
    cams_path = tmp_path / "cams.parquet"
    era5.write_parquet(era5_path)
    cams_times = pl.datetime_range(
        datetime(2018, 1, 1, 0, 15), datetime(2018, 1, 1, 6), interval="15m", eager=True
    ).dt.replace_time_zone("UTC")
    pl.DataFrame({"series_id": "FR", "time": cams_times, "ghi_w_m2": 100.0}).write_parquet(
        cams_path
    )
    weather = read_hourly_weather(
        country=COUNTRY,
        end=datetime(2018, 1, 1, 6),
        sealed=False,
        era5_path=era5_path,
        cams_path=cams_path,
    ).filter(pl.col("series_id") == "FR")
    temperature = dict(weather.select("time", "temperature_2m_mean").iter_rows())
    assert temperature[datetime(2018, 1, 1, 0)] is not None
    assert temperature[datetime(2018, 1, 1, 1)] is None
    assert temperature[datetime(2018, 1, 1, 2)] is None
    assert temperature[datetime(2018, 1, 1, 3)] is not None


def test_the_placebo_carries_the_donor_dates_weather() -> None:
    """Every placebo row holds P's weather at the same local hour of the donor date."""
    rows, _, _ = build_synthetic(month=MONTH)
    placebo = rows.frames["placebo"].filter(pl.col(WEATHER_TIME).is_not_null())
    donors = {
        day: donor_date(day=day, donors=rows.donors)
        for day in placebo["local_date"].unique().to_list()
    }
    weather_day = (
        pl.col(WEATHER_TIME)
        .dt.replace_time_zone("UTC")
        .dt.convert_time_zone(COUNTRY.time_zone)
        .dt.date()
    )
    expected = pl.col("local_date").replace_strict(donors, return_dtype=pl.Date)
    assert placebo.filter(weather_day != expected).is_empty()
    columns = weather_columns(country=COUNTRY)
    own = rows.frames["era5"].select(
        "series_id",
        pl.col("time").alias(WEATHER_TIME),
        *[pl.col(column).alias(f"{column}_own") for column in columns],
    )
    joined = placebo.join(own, on=["series_id", WEATHER_TIME], how="inner")
    assert joined.height > 0.9 * placebo.height
    for column in columns:
        assert joined.filter(pl.col(column).ne_missing(pl.col(f"{column}_own"))).is_empty(), column


def test_cams_hours_need_four_stamps_and_take_the_label_of_the_hour_start(tmp_path: Path) -> None:
    """The CAMS hour ending at 01:00 is labelled 00:00, and a missing 15-minute stamp nulls it."""
    stamps = pl.datetime_range(
        datetime(2018, 1, 1), datetime(2018, 1, 1, 6), interval="1h", eager=True
    ).dt.replace_time_zone("UTC")
    bases = {
        "t2m_k": 280.0,
        "d2m_k": 270.0,
        "t925_k": 275.0,
        "u10_m_s": 1.0,
        "v10_m_s": 1.0,
        "inversion_k": 1.0,
        "strd_w_m2": 300.0,
        "tp_mm": 0.1,
    }
    era5 = pl.DataFrame(
        {"series_id": "FR", "time": stamps, "expver_instant": ["0001"] * len(stamps)}
    ).with_columns(
        **{
            column: pl.Series(np.arange(len(stamps), dtype=float) * 2 + base)
            for column, base in bases.items()
        }
    )
    cams_times = pl.datetime_range(
        datetime(2018, 1, 1, 0, 15), datetime(2018, 1, 1, 6), interval="15m", eager=True
    ).dt.replace_time_zone("UTC")
    cams = pl.DataFrame(
        {"series_id": "FR", "time": cams_times, "ghi_w_m2": np.arange(len(cams_times), dtype=float)}
    ).filter(pl.col("time") != datetime(2018, 1, 1, 1, 30, tzinfo=UTC))
    era5_path = tmp_path / "era5.parquet"
    cams_path = tmp_path / "cams.parquet"
    era5.write_parquet(era5_path)
    cams.write_parquet(cams_path)
    weather = read_hourly_weather(
        country=COUNTRY,
        end=datetime(2018, 1, 1, 5),
        sealed=False,
        era5_path=era5_path,
        cams_path=cams_path,
    ).filter(pl.col("series_id") == "FR")
    short_wave = dict(weather.select("time", COUNTRY_SHORT_WAVE).iter_rows())
    # stamps 00:15, 00:30, 00:45, 01:00 hold 0, 1, 2, 3 and make the hour labelled 00:00
    assert short_wave[datetime(2018, 1, 1, 0)] == pytest.approx(1.5)
    # the hour ending at 02:00 lacks the 01:30 stamp, so the hour labelled 01:00 is null
    assert short_wave[datetime(2018, 1, 1, 1)] is None
    # stamps 02:15, 02:30, 02:45, 03:00 hold 8, 9, 10, 11 (values keep their original index)
    assert short_wave[datetime(2018, 1, 1, 2)] == pytest.approx(9.5)


# ---------------------------------------------------------------------------------------------
# Real tables
# ---------------------------------------------------------------------------------------------


@pytest.mark.skipif(not DATA_PRESENT, reason="experiment 789's tables are not on this machine")
def test_a_known_era5_hour_lands_on_the_same_naive_utc_hour_as_the_station_row() -> None:
    """Hour `t` is the mean of ERA5 2 m temperature at stamps `t` and `t + 1 h`, in UTC."""
    from e00779_gate import input_tables

    era5 = pl.read_parquet(ERA5_PATH).filter(
        (pl.col("series_id") == "FR") & (pl.col("time").dt.year() == 2022)
    )
    stamp = datetime(2022, 2, 10, 12)
    stamps = [stamp.replace(tzinfo=UTC), (stamp + timedelta(hours=1)).replace(tzinfo=UTC)]
    raw = era5.filter(pl.col("time").is_in(stamps))["t2m_k"].mean()
    weather = read_hourly_weather(country=COUNTRY, end=datetime(2022, 4, 1), sealed=False).filter(
        (pl.col("series_id") == "FR") & (pl.col("time") >= datetime(2022, 1, 1))
    )
    assert weather["time"].dtype == pl.Datetime("us")
    mapped = weather.filter(pl.col("time") == stamp)["temperature_2m_mean"].item()
    assert isinstance(raw, float)
    assert mapped == pytest.approx(raw - 273.15)
    stations = pl.read_parquet(
        input_tables(settings=FRANCE_798) / "stations_hourly.parquet"
    ).filter(
        (pl.col("series_id") == "FR")
        & pl.col("time").is_between(datetime(2022, 1, 1), datetime(2022, 4, 1))
    )
    correlation = {}
    for shift in (-6, -3, 0, 3, 6):
        joined = (
            weather.select(
                time=pl.col("time") + pl.duration(hours=shift), era5="temperature_2m_mean"
            )
            .join(stations.select("time", "temperature_c"), on="time")
            .drop_nulls()
        )
        correlation[shift] = joined.select(pl.corr("era5", "temperature_c")).item()
    assert correlation[0] > 0.98
    assert correlation[0] > max(correlation[shift] for shift in (-6, -3, 3, 6))


@pytest.mark.skipif(not DATA_PRESENT, reason="experiment 789's tables are not on this machine")
def test_no_row_at_or_after_the_sealed_months_is_read() -> None:
    """The weather read for a late fold stops before the sealed months and the step-0 cut-off."""
    end = datetime(2026, 4, 1)
    weather = read_hourly_weather(country=COUNTRY, end=end, sealed=False)
    assert weather.select(pl.col("time").max() < end).item()
    assert weather.select(before_sealed(country=COUNTRY, sealed=False).all()).item()


def test_step0_rows_feed_the_network_in_pretraining_mode() -> None:
    """Step 0's arrays have the layout's width, and one forward pass of the network runs."""
    torch = pytest.importorskip("torch")
    from e00779_model import FranceK1, Widths
    from e00779_world import build_arrays, expected_table, fit_target_scale, step_standardiser

    rows, layout, _ = build_synthetic(month=MONTH)
    frame = rows.frames["placebo"]
    train, held = select_rows_798(
        settings=FRANCE_798, frame=frame, step=STEP_ERA5_PRETRAIN, month=MONTH, layout=layout
    )
    assert held.height > 0
    standardiser = step_standardiser(
        arm=ARM["placebo"], step=STEP_ERA5_PRETRAIN, layout=layout, train=train, previous=None
    )
    assert set(standardiser) == set(layout.features)
    table, table_start = expected_table(
        rows=frame, layout=layout, standardiser=standardiser, country=COUNTRY
    )
    arrays = build_arrays(
        settings=FRANCE_798,
        rows=train.head(2000),
        layout=layout,
        standardiser=standardiser,
        scale=fit_target_scale(frame=train, country=COUNTRY),
        table=table,
        table_start=table_start,
    )
    assert arrays.imputed == 0
    widths = Widths.of(layout=layout)
    assert arrays.x.shape[1] == widths.n_features + 9
    last = step0_layout(settings=FRANCE_798, arm=ARM["p"], step=STEPS_BY_ARM["p"][-1])
    model = FranceK1(n_series=13, n_knots=3, widths=Widths.of(layout=last))
    model.table = torch.tensor(table)
    model.pretraining = True
    model.use_widths(widths=widths)
    out = model(torch.tensor(arrays.x[:64]), torch.tensor(arrays.series[:64]))
    assert out.shape == (64, 9)
    assert bool(torch.isfinite(out).all())
