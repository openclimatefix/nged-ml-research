# ruff: noqa: DTZ001, E402 - experiment 778's tables hold naive UTC times; sys.path is set first
"""Tests of experiment 780's grid builder on a synthetic world, with no file and no torch.

`tiny_world` builds a world of 2 series over 60 winter days whose local hour `c` starts at UTC
hour `c - 1`, with the 08:00 UTC origin's cutoff, origin, and permitted run, so every rule of
`assert_history_known` can be tested against values set by hand. The network and tooling tests are
in `test_e00780_network.py`.
"""

import sys
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00780_paths import add_to_sys_path

add_to_sys_path()

from e00779_world import OriginError, layout_for
from e00780_settings import (
    ABLATION_ARMS,
    CONTROL_ARMS,
    EXTRA_COLUMN,
    FRANCE_780,
    N_COLUMNS,
    N_HISTORY,
    SCREEN_ONLY_ARMS,
    plan_jobs,
)
from e00780_world import (
    EPOCH,
    NO_HOUR,
    DayAxis,
    World,
    assert_history_known,
    draw_placebo,
    history_ages,
    history_index,
    history_inputs,
    hour_stamp_of,
    with_column_index,
)

FIRST_DAY = date(2024, 11, 1)
N_DAYS = 60
N_WEATHER = 2
N_DATETIME = 3
PUBLICATION_DELAY = 9
MAX_LEAD = 71


def tiny_world(*, n_days: int = N_DAYS, seed: int = 0) -> World:
    """Return a synthetic world of 2 series whose times follow the 08:00 UTC origin's rules."""
    rng = np.random.default_rng(seed)
    n_series = 2
    base = hour_stamp_of(instant=datetime.combine(FIRST_DAY, datetime.min.time()))
    day = np.arange(n_days)[:, None]
    column = np.arange(N_COLUMNS)[None, :]
    exists = np.broadcast_to(column < EXTRA_COLUMN, (n_days, N_COLUMNS)).copy()
    token_hour = np.where(exists, base + 24 * day + column - 1, NO_HOUR).astype(np.int64)
    own_run = np.where(exists, (token_hour // 24) * 24, NO_HOUR)
    permitted = base + 24 * (np.arange(n_days) - 2)
    before = np.vstack([np.full((1, N_COLUMNS), NO_HOUR), token_hour[:-1]])
    row1_run = np.where(
        before != NO_HOUR, np.minimum((before // 24) * 24, permitted[:, None]), NO_HOUR
    )
    shape = (n_series, n_days, N_COLUMNS)
    demand = rng.uniform(40_000, 60_000, size=shape)
    demand[:, ~exists] = np.nan
    weather = rng.normal(size=(*shape, N_WEATHER))
    weather[:, ~exists] = np.nan
    row1_weather = weather + 100.0  # Row 1's weather comes from an older run, so it differs.
    row1_weather[:, 0] = np.nan
    return World(
        axis=DayAxis(first_day=FIRST_DAY, n_days=n_days),
        series_ids=("FR", "R1"),
        token_hour=token_hour,
        token_exists=exists,
        day_type=(np.arange(n_days) + FIRST_DAY.weekday()) % 7,
        demand_mw=demand,
        weather_columns=("w0", "w1"),
        own_weather=weather,
        own_run=np.broadcast_to(own_run, shape).copy(),
        row1_weather=row1_weather,
        row1_run=np.broadcast_to(row1_run, shape).copy(),
        datetime_columns=("d0", "d1", "d2"),
        datetime=rng.normal(size=(*shape, N_DATETIME)),
        top_columns=("w0", "w1"),
        top=rng.normal(size=(*shape, N_WEATHER)),
        top_present=np.broadcast_to(exists, shape).copy(),
        target_mw=demand.copy(),
        factor=np.where(np.arange(n_series)[:, None] == 0, 1.0, 0.1) * np.ones((1, n_days)),
        top_run=np.broadcast_to(permitted, (n_series, n_days)).copy(),
        cutoff_hour=base + 24 * (np.arange(n_days) - 1) + 6,
        origin_hour=base + 24 * (np.arange(n_days) - 1) + 8,
        permitted_run_hour=permitted,
        publication_delay_hours=PUBLICATION_DELAY,
        max_lead_hours=MAX_LEAD,
    )


def late_samples(*, world: World) -> tuple[np.ndarray, np.ndarray]:
    """Return every sample whose 14 history days lie inside the world."""
    days = np.arange(N_HISTORY + 1, world.axis.n_days)
    series = np.repeat(np.arange(len(world.series_ids)), len(days))
    return series, np.tile(days, len(world.series_ids))


def test_epoch_is_the_unix_epoch() -> None:
    """Hour stamps count from 1970-01-01 00:00 UTC."""
    assert datetime(1970, 1, 1) == EPOCH
    assert hour_stamp_of(instant=datetime(1970, 1, 2, 3)) == 27


def test_the_repeated_autumn_hour_takes_column_24_and_the_spring_hour_is_missing() -> None:
    """On the autumn change the second 02:00 is column 24; on the spring change 02:00 is absent."""
    autumn = date(2025, 10, 26)
    autumn_hours = [0, 1, 2, 2, *range(3, 24)]
    spring = date(2025, 3, 30)
    spring_hours = [0, 1, *range(3, 24)]
    frame = pl.DataFrame(
        {
            "series_id": ["FR"] * (len(autumn_hours) + len(spring_hours)),
            "time": [datetime(2025, 10, 25, 22) + timedelta(hours=h) for h in range(25)]
            + [datetime(2025, 3, 29, 23) + timedelta(hours=h) for h in range(23)],
            "local_date": [autumn] * 25 + [spring] * 23,
            "local_hour": autumn_hours + spring_hours,
        }
    )
    out = with_column_index(frame=frame)
    autumn_columns = out.filter(pl.col("local_date") == autumn)["column"].to_list()
    assert autumn_columns == [0, 1, 2, EXTRA_COLUMN, *range(3, 24)]
    spring_columns = out.filter(pl.col("local_date") == spring)["column"].to_list()
    assert 2 not in spring_columns
    assert len(spring_columns) == 23


def test_a_local_hour_three_times_raises() -> None:
    """A local hour occurring three times on one day is a data fault."""
    frame = pl.DataFrame(
        {
            "series_id": ["FR"] * 3,
            "time": [datetime(2025, 1, 1, h) for h in range(3)],
            "local_date": [date(2025, 1, 1)] * 3,
            "local_hour": [5, 5, 5],
        }
    )
    with pytest.raises(ValueError, match="more than twice"):
        with_column_index(frame=frame)


def test_the_placebo_draw_is_fixed_by_the_target_day_and_never_repeats() -> None:
    """The same day gives the same draw; another day a different one; no age is drawn twice."""
    pool = np.arange(16, 367)
    first = draw_placebo(settings=FRANCE_780, day=date(2025, 1, 10), pool=pool, size=12)
    again = draw_placebo(settings=FRANCE_780, day=date(2025, 1, 10), pool=pool, size=12)
    other = draw_placebo(settings=FRANCE_780, day=date(2025, 1, 11), pool=pool, size=12)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)
    assert len(np.unique(first)) == 12
    assert first.min() >= 16
    assert first.max() <= 366
    assert (
        len(draw_placebo(settings=FRANCE_780, day=date(2025, 1, 10), pool=pool[:5], size=12)) == 5
    )


def test_arm_q_keeps_rows_1_and_7_and_draws_the_rest_inside_the_window() -> None:
    """Rows 1 and 7 hold ages 1 and 7; the other 12 hold distinct ages from 16 to 366 days."""
    world = tiny_world(n_days=400)
    series = np.array([0, 1])
    day = np.array([399, 399])
    ages = history_ages(
        settings=FRANCE_780, world=world, draw="placebo_keep_day_and_week", series=series, day=day
    )
    assert (ages[:, 0] == 1).all()
    assert (ages[:, 6] == 7).all()
    drawn = np.delete(ages, [0, 6], axis=1)
    assert drawn.min() >= FRANCE_780.placebo_min_age
    assert drawn.max() <= FRANCE_780.placebo_max_age
    assert all(len(np.unique(row)) == 12 for row in drawn)
    full = history_ages(
        settings=FRANCE_780, world=world, draw="placebo_all", series=series, day=day
    )
    assert full.min() >= FRANCE_780.placebo_min_age
    recent = history_ages(settings=FRANCE_780, world=world, draw="recent", series=series, day=day)
    assert recent.tolist() == [list(range(1, 15))] * 2


def test_a_placebo_never_draws_a_day_without_a_complete_row() -> None:
    """A day whose own weather has a gap is never drawn."""
    world = tiny_world(n_days=400)
    world.own_weather[:, 100:300, 5] = np.nan
    ages = history_ages(
        settings=FRANCE_780,
        world=world,
        draw="placebo_all",
        series=np.array([0]),
        day=np.array([399]),
    )
    drawn_days = 399 - ages[0]
    assert not ((drawn_days >= 100) & (drawn_days < 300)).any()


def test_row_1_is_visible_only_to_the_cutoff_and_older_rows_fully() -> None:
    """Row 1's demand ends at 06:00 UTC on the day before; rows 2 to 14 are visible in full."""
    world = tiny_world()
    series, day = np.array([0]), np.array([30])
    ages = history_ages(settings=FRANCE_780, world=world, draw="recent", series=series, day=day)
    index = history_index(world=world, series=series, day=day, ages=ages)
    # Local hour c starts at UTC c - 1, so hours ending by 06:00 UTC are columns 0 to 6.
    assert np.nonzero(index.visible[0, 0])[0].tolist() == list(range(7))
    assert index.visible[0, 1:, :EXTRA_COLUMN].all()
    assert not index.visible[0, :, EXTRA_COLUMN].any()
    assert index.row1[0].tolist() == [True] + [False] * 13
    assert index.row_exists[0].all()


def test_a_row_without_complete_weather_or_before_the_first_day_is_absent() -> None:
    """A history row whose weather has a gap, or whose day precedes the world, does not exist."""
    world = tiny_world()
    world.own_weather[0, 25, 3] = np.nan
    series, day = np.array([0, 0]), np.array([30, 5])
    ages = history_ages(settings=FRANCE_780, world=world, draw="recent", series=series, day=day)
    index = history_index(world=world, series=series, day=day, ages=ages)
    assert not index.row_exists[0, 4]  # Age 5 of day 30 is day 25.
    assert index.row_exists[0, 3]
    assert index.row_exists[1, :5].all()
    assert not index.row_exists[1, 5:].any()
    assert not index.visible[1, 5:].any()


def test_every_history_token_of_the_synthetic_world_is_known_at_its_origin() -> None:
    """The synthetic world passes every rule for each draw."""
    world = tiny_world()
    series, day = late_samples(world=world)
    for draw in ("recent", "placebo_keep_day_and_week", "placebo_all"):
        ages = history_ages(settings=FRANCE_780, world=world, draw=draw, series=series, day=day)
        index = history_index(world=world, series=series, day=day, ages=ages)
        counts = assert_history_known(world=world, series=series, day=day, index=index)
        assert counts["history_tokens"] > 0


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("row1_reads_its_own_run", "newer than permitted"),
        ("run_missing", "no run"),
        ("run_after_origin", "published after the origin"),
        ("lead_too_long", "lead outside the table"),
        ("demand_after_cutoff", "ends after the cutoff"),
        ("cutoff_after_origin", "cutoff not before the origin"),
    ],
)
def test_a_history_token_not_known_at_its_origin_fails(fault: str, message: str) -> None:
    """Each rule of `assert_history_known` catches its own fault."""
    world = tiny_world()
    series, day = np.array([0]), np.array([30])
    ages = history_ages(settings=FRANCE_780, world=world, draw="recent", series=series, day=day)
    index = history_index(world=world, series=series, day=day, ages=ages)
    if fault == "row1_reads_its_own_run":
        world.row1_run[0, 30] = world.own_run[0, 29]
    elif fault == "run_missing":
        world.own_run[0, 25, 4] = NO_HOUR
    elif fault == "run_after_origin":
        world.permitted_run_hour[30] = world.origin_hour[30] + 24
        world.row1_run[0, 30] = world.origin_hour[30] - 2
    elif fault == "lead_too_long":
        world.own_run[0, 20, 4] -= MAX_LEAD + 24
    elif fault == "demand_after_cutoff":
        index.visible[0, 0, 20] = True
    else:
        world.cutoff_hour[30] = world.origin_hour[30]
    with pytest.raises(OriginError, match=message):
        assert_history_known(world=world, series=series, day=day, index=index)


def test_poisoned_demand_after_the_cutoff_never_reaches_a_history_input() -> None:
    """Demand that ends after the cutoff, or lies on or after the target day, changes no input."""
    world = tiny_world()
    series, day = late_samples(world=world)
    for draw in ("recent", "placebo_keep_day_and_week", "placebo_all"):
        for target in np.unique(day)[:5]:
            at = day == target
            s, d = series[at], day[at]
            ages = history_ages(settings=FRANCE_780, world=world, draw=draw, series=s, day=d)
            index = history_index(world=world, series=s, day=d, ages=ages)
            clean = history_inputs(world=world, series=s, day=d, index=index)
            late = (world.token_hour + 1 > world.cutoff_hour[target]) & world.token_exists
            late[target:] = True
            poisoned = replace(world, demand_mw=world.demand_mw.copy())
            poisoned.demand_mw[:, late] = 1e9
            dirty = history_inputs(world=poisoned, series=s, day=d, index=index)
            for a, b in zip(clean, dirty, strict=True):
                assert np.array_equal(a, b)


def test_row_1_reads_the_permitted_run_and_rows_2_to_14_their_own_run() -> None:
    """Row 1's weather is the per-target-day copy; older rows read their own day's weather."""
    world = tiny_world()
    series, day = np.array([1]), np.array([30])
    ages = history_ages(settings=FRANCE_780, world=world, draw="recent", series=series, day=day)
    index = history_index(world=world, series=series, day=day, ages=ages)
    weather, demand = history_inputs(world=world, series=series, day=day, index=index)
    assert np.allclose(weather[0, 0, :EXTRA_COLUMN], world.row1_weather[1, 30, :EXTRA_COLUMN])
    assert np.allclose(weather[0, 1, :EXTRA_COLUMN], world.own_weather[1, 28, :EXTRA_COLUMN])
    assert np.allclose(demand[0, 1, :EXTRA_COLUMN], world.demand_mw[1, 28, :EXTRA_COLUMN] * 0.1)


def test_the_phases_plan_250_chains() -> None:
    """The screen plans 52 chains, the main phase 180, and the ablation 18: 216 + 12 + 4 + 18."""
    screen = plan_jobs(settings=FRANCE_780, phase="screen")
    main = plan_jobs(settings=FRANCE_780, phase="main")
    ablation = plan_jobs(settings=FRANCE_780, phase="ablation", ablation_arm="m-t-mean")
    assert (len(screen), len(main), len(ablation)) == (52, 180, 18)
    placebo = [job for job in screen if job.arm in SCREEN_ONLY_ARMS]
    assert len(placebo) == 12
    controls = [job for job in screen if job.arm in CONTROL_ARMS]
    assert len(controls) == 4
    assert {job.seed for job in controls} == {0}
    assert len(screen) + len(main) - len(placebo) - len(controls) == 216
    assert {job.month for job in ablation} == set(FRANCE_780.base.ablation_months)
    with pytest.raises(ValueError, match="ablation phase"):
        plan_jobs(settings=FRANCE_780, phase="ablation")
    assert set(ABLATION_ARMS) == set(FRANCE_780.ablation_arms)


def test_every_arm_maps_to_a_779_arm_with_its_column_changes() -> None:
    """Each ablation arm drops or adds only its daily temperature columns."""
    m = FRANCE_780.arm(name="m").as_k1_arm()
    mean = FRANCE_780.arm(name="m-t-mean").as_k1_arm()
    assert m.drop == ()
    assert len(mean.drop) == 2
    assert len(mean.add_history) == 1
    assert FRANCE_780.base.experiment_id == 780
    step = FRANCE_780.arm(name="m").steps[-1]
    with_doy = layout_for(settings=FRANCE_780.base, arm=m, step=step)
    no_doy = layout_for(
        settings=FRANCE_780.base, arm=FRANCE_780.arm(name="m-no-doy").as_k1_arm(), step=step
    )
    assert {"doy_sin", "doy_cos"} <= set(with_doy.datetime)
    assert set(with_doy.datetime) - set(no_doy.datetime) == {"doy_sin", "doy_cos"}
    assert no_doy.weather == with_doy.weather
    assert FRANCE_780.base.stop_line_gpu_hours == 75.0
