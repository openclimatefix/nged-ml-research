# ruff: noqa: DTZ001, E402 - the tables hold naive UTC times; sys.path is set first
"""Tests of experiment 801's world: visibility, the placebo draw, day types, and history weather.

The tests build a small synthetic world and read no data file. They need no `torch`.
"""

import sys
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00801_paths import add_to_sys_path

add_to_sys_path()

from e00799_world import OriginError
from e00801_lookahead import check_placebo_window
from e00801_settings import GB_801
from e00801_world import (
    DAY_TYPE_AFTER_HOLIDAY,
    DAY_TYPE_BANK_HOLIDAY,
    DAY_TYPE_CHRISTMAS,
    NO_HOUR,
    NO_SECOND,
    DayAxis,
    VintageIndex,
    World,
    assert_history_known,
    available_seconds,
    day_axis,
    day_types,
    first_fully_visible_row,
    history_ages,
    history_index,
    history_inputs,
    history_weather,
    hour_stamp_of,
    lockdown_days,
    with_column_index,
)

FIRST_DAY = date(2022, 1, 1)
N_DAYS = 420
SERIES = ("GB", "_A")
GSP_DELAY_DAYS = 6
"""A GSP group's first run of day X is published at 00:00 UTC on day X + 6."""
REVISION_DELAY_DAYS = 9
"""A GSP group's second run of day X, 5 MW higher, is published at 00:00 UTC on day X + 9."""
RUN_DELAY_HOURS = 9
DAY_START = hour_stamp_of(instant=datetime(2022, 1, 1))
HOURS = 24 * N_DAYS


def local_tokens(*, n_days: int, time_zone: str) -> np.ndarray:
    """Return (D, 25) the UTC hour stamp of each local hour of each local day, `NO_HOUR` if none.

    Local day `n` is `FIRST_DAY + n`. A repeated local hour of the day the clocks go back takes
    column 24, and the missing local hour of the day the clocks go forward has no token.
    """
    zone = ZoneInfo(time_zone)
    out = np.full((n_days, 25), NO_HOUR, dtype=np.int64)
    seen: set[tuple[int, int]] = set()
    for stamp in range(DAY_START - 24, DAY_START + 24 * n_days + 24):
        local = (datetime(1970, 1, 1, tzinfo=UTC) + timedelta(hours=stamp)).astimezone(zone)
        day = (local.date() - FIRST_DAY).days
        if not 0 <= day < n_days:
            continue
        column = 24 if (day, local.hour) in seen else local.hour
        seen.add((day, local.hour))
        out[day, column] = stamp
    return out


def tiny_world(*, n_days: int = N_DAYS, time_zone: str | None = None) -> World:
    """Return a synthetic world of two series: the national one and one GSP group.

    The national series' hour `h` is published at the end of the hour. The group's hour of day `X`
    has two runs, published at 00:00 UTC on days `X + 6` and `X + 9`, the second 5 MW higher. The
    origin of target day `D` is 09:00 UTC on day `D - 1`, and the ENS run of day `X` is committed
    at 09:00 UTC on day `X`.
    """
    s, hours = len(SERIES), 24 * n_days
    token_hour = np.full((n_days, 25), NO_HOUR, dtype=np.int64)
    token_hour[:, :24] = DAY_START + 24 * np.arange(n_days)[:, None] + np.arange(24)[None]
    if time_zone is not None:
        token_hour = local_tokens(n_days=n_days, time_zone=time_zone)
    exists = token_hour != NO_HOUR
    hour = DAY_START + np.arange(hours)
    published = np.full((s, hours, 2), NO_SECOND, dtype=np.int64)
    value = np.full((s, hours, 2), np.nan, dtype=np.float32)
    published[0, :, 0] = (hour + 1) * 3600
    value[0, :, 0] = 1000.0 + np.arange(hours)
    day_second = (DAY_START + 24 * (np.arange(hours) // 24)) * 3600
    published[1, :, 0] = day_second + GSP_DELAY_DAYS * 86400
    published[1, :, 1] = day_second + REVISION_DELAY_DAYS * 86400
    value[1, :, 0] = 500.0 + np.arange(hours)
    value[1, :, 1] = 505.0 + np.arange(hours)
    vintages = VintageIndex(first_hour=DAY_START, published=published, value=value)
    run = np.broadcast_to(token_hour[None, :, :1] // 24 * 24, (s, n_days, 25)).copy()
    run = np.where(exists[None], run, NO_HOUR)
    run_hours = DAY_START + 24 * np.arange(n_days)
    commit_seconds = (run_hours + RUN_DELAY_HOURS) * 3600
    days = np.arange(n_days)
    origin = DAY_START + 24 * (days - 1) + 9
    permitted = DAY_START + 24 * (days - 1)
    before = token_hour[np.maximum(days - 1, 0)]  # the tokens of the day before each target day
    row1_run = np.minimum(before // 24 * 24, permitted[:, None])[None].repeat(s, axis=0)
    row1_run = np.where(exists[None, np.maximum(days - 1, 0)], row1_run, NO_HOUR)
    row1_run[:, 0] = NO_HOUR
    commit_hours = run_hours
    return World(
        axis=DayAxis(first_day=FIRST_DAY, n_days=n_days),
        series_ids=SERIES,
        token_hour=token_hour,
        token_exists=exists,
        day_type=np.zeros((s, n_days), dtype=np.int64),
        lockdown=np.zeros(n_days, dtype=bool),
        vintages=vintages,
        demand_complete_second=published[:, :, 0].reshape(s, n_days, 24).max(axis=-1),
        weather_columns=("a", "b"),
        own_weather=np.ones((s, n_days, 25, 2), dtype=np.float32),
        own_pair=np.ones((s, n_days, 25, 2), dtype=np.float32),
        own_run=run,
        own_available=available_seconds(
            runs=run, commit_hours=commit_hours, commit_seconds=commit_seconds
        ),
        row1_weather=np.ones((s, n_days, 25, 2), dtype=np.float32),
        row1_pair=np.ones((s, n_days, 25, 2), dtype=np.float32),
        row1_run=row1_run,
        row1_available=available_seconds(
            runs=row1_run, commit_hours=commit_hours, commit_seconds=commit_seconds
        ),
        datetime_columns=(),
        datetime=np.zeros((s, n_days, 25, 0), dtype=np.float32),
        capacity_raw=np.zeros((s, n_days, 2), dtype=np.float32),
        top_columns=(),
        top=np.zeros((s, n_days, 25, 0), dtype=np.float32),
        top_present=np.ones((s, n_days, 25), dtype=bool),
        target_mw=np.zeros((s, n_days, 25), dtype=np.float32),
        top_run=np.zeros((s, n_days), dtype=np.int64),
        cutoff_hour=origin - 1,
        origin_hour=origin,
        permitted_run_hour=permitted,
        commit_hours=commit_hours,
        commit_seconds=commit_seconds,
        max_lead_hours=71,
    )


def recent_index(*, world: World, series: int, day: int):  # noqa: ANN201 - a dataclass of numpy arrays
    """Return the history index of one sample with ages 1 to 14."""
    s, d = np.array([series]), np.array([day])
    ages = history_ages(settings=GB_801, world=world, draw="recent", series=s, day=d)
    return s, d, history_index(world=world, series=s, day=d, ages=ages)


# ---------------------------------------------------------------------------------------------
# Vintage lookup and per-token visibility
# ---------------------------------------------------------------------------------------------


def test_vintage_lookup_hand_checked_with_equality_at_the_origin() -> None:
    """A run published exactly at the origin is read; one second later it is not."""
    world = tiny_world(n_days=30)
    hour = DAY_START + 24 * 3 + 5
    published = world.vintages.published[1, hour - DAY_START]
    first, second = int(published[0]), int(published[1])
    series, hours = np.array([1, 1, 1, 1]), np.full(4, hour)
    known = np.array([first - 1, first, second - 1, second])
    value, stamp = world.vintages.lookup(series=series, hours=hours, known_by=known)
    base = 500.0 + (hour - DAY_START)
    assert np.isnan(value[0])
    assert stamp[0] == NO_SECOND
    assert value[1] == pytest.approx(base)
    assert stamp[1] == first
    assert value[2] == pytest.approx(base)
    assert stamp[2] == first
    assert value[3] == pytest.approx(base + 5.0)
    assert stamp[3] == second


def test_gsp_hidden_rows_one_to_six_and_equality_at_the_origin() -> None:
    """A GSP group sees rows 7 to 14 only, and the national series every row up to the cutoff."""
    world = tiny_world()
    target = 200
    _, _, gsp = recent_index(world=world, series=1, day=target)
    assert gsp.row_exists[0].all()  # rows 1 to 6 keep their weather
    assert not gsp.visible[0, :6].any()
    assert gsp.visible[0, 6:, :24].all()
    # Row 7's day (target - 7) is published at 00:00 on target - 1, before the 09:00 origin.
    expected = 500.0 + (world.token_hour[target - 7, :24] - DAY_START)
    assert np.allclose(gsp.demand_mw[0, 6, :24], expected)
    _, _, national = recent_index(world=world, series=0, day=target)
    assert national.row_exists[0].all()
    assert national.visible[0, 1:, :24].all()
    row1 = national.visible[0, 0]
    assert row1[:8].all()
    assert not row1[8:].any()
    assert first_fully_visible_row(world=world, index=national)[0] == 2
    assert first_fully_visible_row(world=world, index=gsp)[0] == 7


def test_two_origins_read_two_runs_of_one_token() -> None:
    """Two samples that share a history token but not an origin read different runs."""
    world = tiny_world()
    token_day = 150
    early, late = token_day + 8, token_day + 10  # ages 8 and 10 of two target days
    # Run 2 of day X is published at 00:00 on X + 9; the origin of target day D is D - 1, 09:00.
    _, _, first = recent_index(world=world, series=1, day=early)
    _, _, second = recent_index(world=world, series=1, day=late)
    column = 3
    one = first.demand_mw[0, 7, column]
    two = second.demand_mw[0, 9, column]
    base = 500.0 + (world.token_hour[token_day, column] - DAY_START)
    assert one == pytest.approx(base)
    assert two == pytest.approx(base + 5.0)
    assert second.published[0, 9, column] > first.published[0, 7, column]


def test_lockdown_history_is_masked() -> None:
    """A history day in a lockdown window never has a visible demand token; its weather stays."""
    world = tiny_world()
    window = ((FIRST_DAY + timedelta(days=190), FIRST_DAY + timedelta(days=192)),)
    locked = replace(world, lockdown=lockdown_days(axis=world.axis, windows=window))
    _, _, index = recent_index(world=locked, series=0, day=200)
    hidden = [200 - 190, 200 - 191, 200 - 192]
    for age in hidden:
        assert index.row_exists[0, age - 1]
        assert not index.visible[0, age - 1].any()
    assert index.row_exists[0, 0]


def test_assert_history_known_passes_and_catches_each_tampering() -> None:
    """The check passes on a correct index and names each rule a tampered index breaks."""
    world = tiny_world()
    s, d, index = recent_index(world=world, series=1, day=200)
    counts = assert_history_known(world=world, series=s, day=d, index=index)
    assert counts["visible_demand_tokens"] == 8 * 24

    late = replace(index, published=index.published.copy())
    late.published[index.visible] = world.origin_hour[200] * 3600 + 1
    with pytest.raises(OriginError, match="published after the origin"):
        assert_history_known(world=world, series=s, day=d, index=late)

    committed = replace(world, own_available=world.own_available.copy())
    committed.own_available[:, 190] = world.origin_hour[200] * 3600 + 1
    with pytest.raises(OriginError, match="committed after the origin"):
        assert_history_known(world=committed, series=s, day=d, index=index)

    newer = replace(world, own_run=world.own_run.copy())
    newer.own_run[:, 190] = world.permitted_run_hour[200] + 24
    with pytest.raises(OriginError, match="newer than permitted"):
        assert_history_known(world=newer, series=s, day=d, index=index)

    locked = replace(world, lockdown=world.lockdown.copy())
    locked.lockdown[190] = True
    with pytest.raises(OriginError, match="lockdown"):
        assert_history_known(world=locked, series=s, day=d, index=index)


def test_row_whose_run_was_committed_after_the_origin_does_not_exist() -> None:
    """A row whose own run is committed after the origin is dropped, not read."""
    world = tiny_world()
    late = replace(world, own_available=world.own_available.copy())
    late.own_available[:, 190] = world.origin_hour[200] * 3600 + 1
    _, _, index = recent_index(world=late, series=0, day=200)
    assert not index.row_exists[0, 200 - 190 - 1]
    assert index.row_exists[0, 200 - 191 - 1]


def test_row_one_reads_a_run_committed_exactly_at_the_origin() -> None:
    """Row 1 reads the day before's run, which is committed at the origin (equality admitted)."""
    world = tiny_world()
    s, d, index = recent_index(world=world, series=0, day=200)
    assert index.row_exists[0, 0]
    assert world.row1_available[0, 200, 0] == world.origin_hour[200] * 3600
    assert_history_known(world=world, series=s, day=d, index=index)


def test_poison_of_values_a_sample_must_not_read_changes_no_input() -> None:
    """Poisoning later vintages, later hours, and later weather leaves the history inputs equal."""
    world = tiny_world()
    target = 250
    series = np.array([0, 1, 0, 1])
    day = np.array([target, target, target - 1, target - 1])
    ages = history_ages(settings=GB_801, world=world, draw="recent", series=series, day=day)
    clean_index = history_index(world=world, series=series, day=day, ages=ages)
    clean = history_inputs(world=world, series=series, day=day, index=clean_index)
    vintages = world.vintages
    hour = vintages.first_hour + np.arange(vintages.published.shape[1])
    late = vintages.published > world.origin_hour[day].max() * 3600
    late |= (hour + 1 > world.cutoff_hour[day].min())[None, :, None]
    # Poison only what the earlier target day (target - 1) must not read, and check that day.
    keep = np.isin(np.arange(len(day)), [2, 3])
    sub_series, sub_day, sub_ages = series[keep], day[keep], ages[keep]
    reference_index = history_index(world=world, series=sub_series, day=sub_day, ages=sub_ages)
    reference = history_inputs(world=world, series=sub_series, day=sub_day, index=reference_index)
    poisoned_value = np.where(
        (vintages.published > world.origin_hour[target - 1] * 3600)
        | (hour + 1 > world.cutoff_hour[target - 1])[None, :, None],
        1e9,
        vintages.value,
    ).astype(np.float32)
    own_weather = world.own_weather.copy()
    own_weather[:, target - 1 :] = 1e9
    dirty = replace(
        world,
        vintages=VintageIndex(
            first_hour=vintages.first_hour, published=vintages.published, value=poisoned_value
        ),
        own_weather=own_weather,
    )
    dirty_index = history_index(world=dirty, series=sub_series, day=sub_day, ages=sub_ages)
    poisoned = history_inputs(world=dirty, series=sub_series, day=sub_day, index=dirty_index)
    assert np.array_equal(reference_index.visible, dirty_index.visible)
    for before, after in zip(reference, poisoned, strict=True):
        assert np.array_equal(before, after)
    assert clean[2].max() < 1e8


# ---------------------------------------------------------------------------------------------
# The placebo draw
# ---------------------------------------------------------------------------------------------


def test_placebo_keeps_rows_one_and_seven_and_draws_only_complete_older_days() -> None:
    """Arm q keeps ages 1 and 7, draws 12 distinct ages from 16 to 366, skipping bad days."""
    world = tiny_world()
    incomplete = replace(
        world,
        own_weather=world.own_weather.copy(),
        demand_complete_second=world.demand_complete_second.copy(),
    )
    incomplete.own_weather[:, 60:200, 5, 0] = np.nan  # a hole in the weather of days 60 to 199
    incomplete.demand_complete_second[1, 210:260] = NO_SECOND  # never fully published
    incomplete = replace(
        incomplete,
        lockdown=lockdown_days(axis=world.axis, windows=((date(2022, 9, 1), date(2022, 9, 20)),)),
    )
    series = np.array([0, 1, 1])
    day = np.array([400, 400, 401])
    ages = history_ages(
        settings=GB_801, world=incomplete, draw="placebo_keep_day_and_week", series=series, day=day
    )
    assert (ages[:, 0] == 1).all()
    assert (ages[:, 6] == 7).all()
    drawn = np.delete(ages, [0, 6], axis=1)
    assert ((drawn >= 16) & (drawn <= 366)).all()
    for k in range(len(day)):
        assert len(set(drawn[k].tolist())) == 12
        hist_days = day[k] - drawn[k]
        assert incomplete.placebo_pool_ok()[series[k], hist_days].all()
        origin = incomplete.origin_hour[day[k]] * 3600
        assert (incomplete.demand_complete_second[series[k], hist_days] <= origin).all()
    # The draw is a fixed function of the target day: series 0 and 1 share it on day 400
    # when both series have the same complete days.
    same = history_ages(
        settings=GB_801, world=world, draw="placebo_keep_day_and_week", series=series, day=day
    )
    again = history_ages(
        settings=GB_801, world=world, draw="placebo_keep_day_and_week", series=series, day=day
    )
    assert np.array_equal(same, again)
    assert np.array_equal(same[0], same[1])


def test_placebo_draw_is_shorter_where_the_pool_is_small() -> None:
    """Early in the range fewer than 12 older days exist, so the draw has absent rows."""
    world = tiny_world()
    ages = history_ages(
        settings=GB_801,
        world=world,
        draw="placebo_keep_day_and_week",
        series=np.array([0]),
        day=np.array([25]),
    )
    assert (ages[0] == -1).sum() == 2  # only ages 16 to 25 exist
    assert ages[0, -2:].tolist() == [-1, -1]


# ---------------------------------------------------------------------------------------------
# Day types
# ---------------------------------------------------------------------------------------------


def test_day_type_precedence_and_scottish_holidays() -> None:
    """The Christmas period beats a bank holiday, which beats the day after one."""
    axis = day_axis(first_day=date(2024, 3, 25), last_day=date(2025, 1, 3))
    england = {date(2024, 3, 29), date(2024, 4, 1), date(2024, 12, 25), date(2024, 12, 26)}
    england |= {date(2025, 1, 1)}
    scotland = {date(2024, 3, 29), date(2024, 8, 5), date(2024, 12, 25), date(2025, 1, 1)}
    scotland |= {date(2025, 1, 2)}
    types = day_types(
        axis=axis,
        series_ids=("GB", "_A", "_N", "_P"),
        holidays={"england-and-wales": england, "scotland": scotland},
    )

    def kind(series: str, day: date) -> int:
        row = ("GB", "_A", "_N", "_P").index(series)
        return int(types[row, axis.number(day=day)])

    assert kind("GB", date(2024, 3, 29)) == DAY_TYPE_BANK_HOLIDAY  # Good Friday
    assert kind("GB", date(2024, 3, 30)) == 5  # the Saturday after is a Saturday
    assert kind("GB", date(2024, 4, 1)) == DAY_TYPE_BANK_HOLIDAY  # Easter Monday
    assert kind("GB", date(2024, 4, 2)) == DAY_TYPE_AFTER_HOLIDAY
    assert kind("GB", date(2024, 4, 3)) == 2
    assert kind("GB", date(2024, 8, 5)) == 0  # Scotland's summer bank holiday is a Monday
    assert kind("_N", date(2024, 8, 5)) == DAY_TYPE_BANK_HOLIDAY
    assert kind("_P", date(2024, 8, 6)) == DAY_TYPE_AFTER_HOLIDAY
    assert kind("_A", date(2024, 8, 6)) == 1
    for series in ("GB", "_N"):
        for day in (date(2024, 12, 24), date(2024, 12, 25), date(2024, 12, 31), date(2025, 1, 1)):
            assert kind(series, day) == DAY_TYPE_CHRISTMAS
    assert kind("GB", date(2025, 1, 2)) == DAY_TYPE_AFTER_HOLIDAY  # the day after 1 January
    assert kind("GB", date(2025, 1, 3)) == 4  # a Friday
    assert kind("_N", date(2025, 1, 2)) == DAY_TYPE_BANK_HOLIDAY  # Scotland's 2 January
    assert kind("_N", date(2025, 1, 3)) == DAY_TYPE_AFTER_HOLIDAY


# ---------------------------------------------------------------------------------------------
# Columns and history weather
# ---------------------------------------------------------------------------------------------


def test_repeated_autumn_hour_goes_to_column_24() -> None:
    """The second occurrence of a local hour takes column 24."""
    times = pl.datetime_range(
        datetime(2024, 10, 26, 22), datetime(2024, 10, 27, 3), interval="1h", eager=True
    )
    frame = pl.DataFrame({"series_id": "GB", "time": times}).with_columns(
        local=pl.col("time").dt.replace_time_zone("UTC").dt.convert_time_zone("Europe/London")
    )
    frame = frame.with_columns(
        local_date=pl.col("local").dt.date(), local_hour=pl.col("local").dt.hour().cast(pl.Int8)
    )
    columns = with_column_index(frame=frame.drop("local"))
    on_change = columns.filter(pl.col("local_date") == date(2024, 10, 27))
    assert on_change["column"].to_list() == [0, 1, 24, 2, 3]


def test_history_weather_fallback_and_row_one_cap() -> None:
    """A missing run falls back to the newest older run that reaches the token; row 1 is capped."""
    runs = [datetime(2024, 1, 1) + timedelta(days=k) for k in range(8)]
    runs.pop(5)  # the run of 6 January is missing
    valid = pl.datetime_range(
        datetime(2024, 1, 1), datetime(2024, 1, 12), interval="1h", eager=True
    )
    rows = []
    for run in runs:
        frame = pl.DataFrame({"valid_time": valid}).with_columns(
            init_time=pl.lit(run),
            lead_hours=((pl.col("valid_time") - pl.lit(run)).dt.total_hours()).cast(pl.Int16),
            series_id=pl.lit("GB"),
            a=pl.col("valid_time").dt.ordinal_day().cast(pl.Float32) + pl.lit(run).dt.day() * 100,
            b=pl.lit(1.0, dtype=pl.Float32),
            wind_speed_100m_mean=pl.lit(2.0, dtype=pl.Float32),
            downward_short_wave_radiation_flux_surface_mean=pl.lit(3.0, dtype=pl.Float32),
        )
        rows.append(frame.filter((pl.col("lead_hours") >= 0) & (pl.col("lead_hours") <= 71)))
    ens = pl.concat(rows).cast({"init_time": pl.Datetime("us"), "valid_time": pl.Datetime("us")})
    axis = day_axis(first_day=date(2024, 1, 1), last_day=date(2024, 1, 10))
    tokens = pl.DataFrame(
        {
            "time": pl.datetime_range(
                datetime(2024, 1, 1), datetime(2024, 1, 9, 23), interval="1h", eager=True
            )
        }
    )
    tokens = tokens.with_columns(
        series_id=pl.lit("GB"),
        local_date=pl.col("time").dt.date(),
        column=pl.col("time").dt.hour().cast(pl.Int64),
    )
    permitted = pl.DataFrame(
        {
            "target_date": [date(2024, 1, 3), date(2024, 1, 9)],
            "permitted_run": [datetime(2024, 1, 1), datetime(2024, 1, 7)],
        }
    ).cast({"permitted_run": pl.Datetime("us")})
    own, _, own_run, row1, _, row1_run = history_weather(
        grid=tokens,
        ens=ens,
        axis=axis,
        series_ids=("GB",),
        columns=("a", "b"),
        permitted=permitted,
        max_lead_hours=71,
    )
    day6 = axis.number(day=date(2024, 1, 6))
    day5 = axis.number(day=date(2024, 1, 5))
    stamp = {k: hour_stamp_of(instant=datetime(2024, 1, 1) + timedelta(days=k)) for k in range(10)}
    assert (own_run[0, day6, :24] == stamp[4]).all()  # the run of 6 January is missing
    assert (own_run[0, day5, :24] == stamp[4]).all()
    assert (own_run[0, axis.number(day=date(2024, 1, 7)), :24] == stamp[6]).all()
    # Row 1 of target 3 January is the day before (2 January), capped at the 1 January run.
    day2 = axis.number(day=date(2024, 1, 3))
    assert (row1_run[0, day2, :24] == stamp[0]).all()
    assert not np.isnan(own[0, day6, :24]).any()
    assert np.isnan(row1[0, axis.number(day=date(2024, 1, 5)), 0, 0])  # 5 January is not a target
    # Row 1 of target 9 January: tokens of 8 January with the 7 January run permitted.
    assert (row1_run[0, axis.number(day=date(2024, 1, 9)), :24] == stamp[6]).all()


def test_available_seconds_of_a_run_missing_from_the_commit_table_is_never_admitted() -> None:
    """A run with no commit time reads as `NO_SECOND`."""
    runs = np.array([10, 20, NO_HOUR])
    out = available_seconds(
        runs=runs, commit_hours=np.array([10, 30]), commit_seconds=np.array([111, 333])
    )
    assert out.tolist() == [111, NO_SECOND, NO_SECOND]


def test_day_axis_numbers() -> None:
    """Day numbers count local dates from the first day."""
    axis = day_axis(first_day=date(2024, 1, 1), last_day=date(2024, 1, 31))
    assert axis.n_days == 31
    assert axis.number(day=date(2024, 1, 11)) == 10
    assert axis.day(number=10) == date(2024, 1, 11)


# ---------------------------------------------------------------------------------------------
# Rows with hidden demand, late publications, and the clock changes
# ---------------------------------------------------------------------------------------------


def test_placebo_pool_ignores_what_was_published_after_the_sample_origin() -> None:
    """A day whose last token was published after a sample's origin is not in that sample's pool."""
    world = tiny_world()
    target = 150
    origin = int(world.origin_hour[target]) * 3600
    late = replace(world, demand_complete_second=world.demand_complete_second.copy())
    late.demand_complete_second[:, 100:] = origin + 1
    ages = history_ages(
        settings=GB_801,
        world=late,
        draw="placebo_keep_day_and_week",
        series=np.array([0]),
        day=np.array([target]),
    )
    drawn = np.delete(ages[0], [0, 6])
    assert (target - drawn[drawn >= 0] < 100).all()
    # Two hundred days later the same days were published long before the origin.
    later = history_ages(
        settings=GB_801,
        world=late,
        draw="placebo_keep_day_and_week",
        series=np.array([0]),
        day=np.array([target + 200]),
    )
    days = target + 200 - np.delete(later[0], [0, 6])
    assert (days >= 100).any()


def test_a_row_with_one_or_all_demand_tokens_unpublished_still_exists() -> None:
    """A missing INDO hour does not drop its row, and a hidden GSP row keeps its weather."""
    world = tiny_world()
    published = world.vintages.published.copy()
    day = 190
    published[0, 24 * day + 5 - 0, :] = NO_SECOND  # one national token of day 190, hour 5
    holey = replace(
        world,
        vintages=VintageIndex(
            first_hour=DAY_START, published=published, value=world.vintages.value
        ),
    )
    _, _, index = recent_index(world=holey, series=0, day=200)
    row = 200 - day - 1
    assert index.row_exists[0, row]
    assert index.visible[0, row, :24].sum() == 23
    assert not index.visible[0, row, 5]
    _, _, gsp = recent_index(world=holey, series=1, day=200)
    assert gsp.row_exists[0, 0]
    assert not gsp.visible[0, 0].any()
    assert np.all(
        history_inputs(world=holey, series=np.array([1]), day=np.array([200]), index=gsp)[0][0, 0]
        != 0
    )


BST_DAY = (date(2022, 6, 15) - FIRST_DAY).days
SPRING_DAY = (date(2022, 3, 27) - FIRST_DAY).days
AUTUMN_DAY = (date(2022, 10, 30) - FIRST_DAY).days


def test_clock_changes_give_23_and_25_tokens_and_the_summer_cutoff_shifts_by_one_hour() -> None:
    """Local hours map to UTC hours across BST; the visible tokens follow the UTC cutoff."""
    world = tiny_world(time_zone="Europe/London")
    assert world.token_exists[SPRING_DAY].sum() == 23
    assert world.token_exists[AUTUMN_DAY].sum() == 25
    assert world.token_exists[AUTUMN_DAY, 24]
    assert world.token_exists[BST_DAY, :24].all()
    # In BST local hour 0 is 23:00 UTC of the day before, so nine local hours end by 08:00 UTC.
    _, _, summer = recent_index(world=world, series=0, day=BST_DAY + 1)
    assert summer.visible[0, 0, :24].sum() == 9
    _, _, winter = recent_index(world=world, series=0, day=20)
    assert winter.visible[0, 0, :24].sum() == 8
    # The first fully visible national row is row 2 either way.
    assert first_fully_visible_row(world=world, index=summer)[0] == 2


def test_repeated_autumn_hour_is_visible_with_its_own_value_and_the_spring_gap_is_not_read() -> (
    None
):
    """Column 24 of the autumn day holds the second 01:00 and is read; the missing hour is not."""
    world = tiny_world(time_zone="Europe/London")
    s, d, index = recent_index(world=world, series=0, day=AUTUMN_DAY + 5)
    row = 5 - 1
    assert index.visible[0, row, 24]
    stamp = world.token_hour[AUTUMN_DAY, 24]
    assert index.demand_mw[0, row, 24] == pytest.approx(1000.0 + (stamp - DAY_START))
    assert stamp - world.token_hour[AUTUMN_DAY, 1] == 1  # the repeat is the next UTC hour
    assert_history_known(world=world, series=s, day=d, index=index)
    _, _, spring = recent_index(world=world, series=0, day=SPRING_DAY + 4)
    assert spring.visible[0, 3].sum() == 23
    assert not spring.visible[0, 3, 1]  # local 01:00 does not exist on 27 March
    assert first_fully_visible_row(world=world, index=spring)[0] == 2
    for series in (0, 1):
        for target in (SPRING_DAY + 1, SPRING_DAY + 2, AUTUMN_DAY + 1, AUTUMN_DAY + 2):
            s, d, index = recent_index(world=world, series=series, day=target)
            assert_history_known(world=world, series=s, day=d, index=index)


def test_row_one_weather_check_ignores_the_hour_that_does_not_exist() -> None:
    """The day after the spring change has a 23-token row 1, and NaN in the gap is not a hole."""
    world = tiny_world(time_zone="Europe/London")
    weather = world.row1_weather.copy()
    target = SPRING_DAY + 1
    weather[:, target, ~world.token_exists[SPRING_DAY]] = np.nan
    gap = replace(world, row1_weather=weather)
    assert gap.row1_ok()[:, target].all()
    weather[0, target, 3] = np.nan  # an existing token with no weather
    hole = replace(world, row1_weather=weather)
    assert not hole.row1_ok()[0, target]
    assert hole.row1_ok()[1, target]


def drawn_placebo(*, world: World) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the series, target days, and ages of arm q's draw on a few days of the tiny world."""
    series = np.array([0, 1, 1])
    day = np.array([400, 400, 401])
    ages = history_ages(
        settings=GB_801, world=world, draw="placebo_keep_day_and_week", series=series, day=day
    )
    return series, day, ages


def test_the_placebo_guard_passes_a_clean_draw_and_names_each_unusable_drawn_day() -> None:
    """A lockdown day, a hole in the weather, or a late publication in a drawn row is an error."""
    world = tiny_world()
    series, day, ages = drawn_placebo(world=world)
    kwargs = {"settings": GB_801, "series": series, "day": day, "draw": "placebo_keep_day_and_week"}
    assert check_placebo_window(world=world, ages=ages, **kwargs) == 3 * 12
    drawn_day = int(day[0] - ages[0, 3])
    locked = replace(world, lockdown=world.lockdown.copy())
    locked.lockdown[drawn_day] = True
    with pytest.raises(AssertionError, match="a lockdown day"):
        check_placebo_window(world=locked, ages=ages, **kwargs)
    holey = replace(world, own_weather=world.own_weather.copy())
    holey.own_weather[0, drawn_day, 3, 0] = np.nan
    with pytest.raises(AssertionError, match="incomplete weather"):
        check_placebo_window(world=holey, ages=ages, **kwargs)
    late = replace(world, demand_complete_second=world.demand_complete_second.copy())
    late.demand_complete_second[0, drawn_day] = world.origin_hour[day[0]] * 3600 + 1
    with pytest.raises(AssertionError, match="unpublished at the origin"):
        check_placebo_window(world=late, ages=ages, **kwargs)
    # The kept rows 1 and 7 are not drawn, so a lockdown on them is not this guard's business.
    kept = replace(world, lockdown=world.lockdown.copy())
    kept.lockdown[day[0] - 1] = True
    assert check_placebo_window(world=kept, ages=ages, **kwargs) == 3 * 12
