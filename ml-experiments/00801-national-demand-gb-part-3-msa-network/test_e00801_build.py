# ruff: noqa: DTZ001, E402 - the tables hold naive UTC times; sys.path is set first
"""Tests of `build_world` on small synthetic tables of experiment 793's and 799's layout.

The tables hold two series over 30 days that include the spring clock change (27 March 2022). The
tests read no data file and need no `torch`.
"""

import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00801_paths import add_to_sys_path

add_to_sys_path()

from e00799_settings import NATIONAL_SERIES_ID
from e00799_world import CAPACITY_LEVEL_COLUMNS, DATETIME_COLUMNS, Layout, layout_for
from e00801_settings import GB_801
from e00801_world import (
    NO_HOUR,
    PAIR_COLUMNS,
    VintageIndex,
    World,
    build_world,
    ens_means_cache_is_current,
    ens_means_columns,
    hour_stamp_of,
    second_stamp_of,
    with_column_index,
)

FIRST_DAY = date(2022, 3, 14)
N_DAYS = 30
FIRST_TARGET = 4
"""Days before this one carry no ENS row, so they are history days only."""
SERIES = (NATIONAL_SERIES_ID, "_A")
SPRING = date(2022, 3, 27)
LONDON = ZoneInfo("Europe/London")
GSP_DELAY = timedelta(days=6)


def utc(*, day: date, hour: int = 0) -> datetime:
    """Return a naive UTC instant."""
    return datetime(day.year, day.month, day.day, hour)


@dataclass(frozen=True)
class Tables:
    """The tables `build_world` reads.

    Attributes:
        layout: The arm's layout.
        grid: The date-time grid with its column index.
        ens_rows: The chain's rows of the target days.
        ens_means: The hourly ENS means of every run.
        vintages: The published values.
        commit: The commit time of every run.
    """

    layout: Layout
    grid: pl.DataFrame
    ens_rows: pl.DataFrame
    ens_means: pl.DataFrame
    vintages: pl.DataFrame
    commit: pl.DataFrame


def synthetic_tables() -> Tables:
    """Return the tables `build_world` reads, built from first principles."""
    arm = GB_801.arm(name="m")
    layout = layout_for(settings=GB_801.base, arm=arm.as_k1_arm(), step=arm.steps[-1])
    hours = [
        utc(day=FIRST_DAY - timedelta(days=1)) + timedelta(hours=h)
        for h in range(24 * (N_DAYS + 2))
    ]
    local = [instant.replace(tzinfo=UTC).astimezone(LONDON) for instant in hours]
    grid_rows = [
        {"series_id": series, "time": instant, "local_date": stamp.date(), "local_hour": stamp.hour}
        for series in SERIES
        for instant, stamp in zip(hours, local, strict=True)
        if FIRST_DAY <= stamp.date() < FIRST_DAY + timedelta(days=N_DAYS)
    ]
    grid = with_column_index(
        frame=pl.DataFrame(grid_rows).with_columns(
            **{name: pl.lit(0.5) for name in DATETIME_COLUMNS},
        )
    )
    target = (
        grid.filter(pl.col("local_date") >= pl.lit(FIRST_DAY + timedelta(days=FIRST_TARGET)))
        .with_columns(
            origin_time=(pl.col("local_date").cast(pl.Datetime("us")) - pl.duration(hours=15)),
            ens_init_time=(pl.col("local_date").cast(pl.Datetime("us")) - pl.duration(days=1)),
            target_mw=pl.col("time").dt.hour().cast(pl.Float64) + 100.0,
            **{name: pl.lit(2.0) for name in CAPACITY_LEVEL_COLUMNS},
            **{name: pl.lit(1.0) for name in (*layout.weather, *layout.history, *layout.mixer)},
        )
        .with_columns(measured_cutoff=pl.col("origin_time") - pl.duration(hours=1))
    )
    runs = [utc(day=FIRST_DAY - timedelta(days=3)) + timedelta(days=k) for k in range(N_DAYS + 3)]
    means = [
        {
            "init_time": run,
            "valid_time": run + timedelta(hours=lead),
            "lead_hours": lead,
            "series_id": series,
            **{name: float(lead) for name in ens_means_columns()},
            **dict.fromkeys(PAIR_COLUMNS, 3.0),
        }
        for run in runs
        for lead in range(72)
        for series in SERIES
    ]
    published = [
        {
            "series_id": series,
            "time": instant,
            "published_at": instant + timedelta(hours=1)
            if series == NATIONAL_SERIES_ID
            else utc(day=instant.date()) + GSP_DELAY,
            "value_mw": 1000.0 + h,
        }
        for series in SERIES
        for h, instant in enumerate(hours)
    ]
    return Tables(
        layout=layout,
        grid=grid,
        ens_rows=target,
        ens_means=pl.DataFrame(means).cast({"lead_hours": pl.Int64}),
        vintages=pl.DataFrame(published),
        commit=pl.DataFrame(
            {"init_time": runs, "available_at": [run + timedelta(hours=9) for run in runs]}
        ),
    )


@pytest.fixture(scope="module")
def world() -> World:
    """Build the synthetic world once."""
    tables = synthetic_tables()
    return build_world(
        settings=GB_801,
        grid=tables.grid,
        ens_rows=tables.ens_rows,
        layout=tables.layout,
        ens_means=tables.ens_means,
        vintages=tables.vintages,
        commit=tables.commit,
        holidays={"england-and-wales": {date(2022, 3, 21)}, "scotland": set()},
        series_ids=SERIES,
    )


def day_number(*, day: date) -> int:
    """Return a day's number on the world's axis."""
    return (day - FIRST_DAY).days


def test_the_axis_and_the_tokens_follow_the_local_calendar(world: World) -> None:
    """The axis spans the grid's local days, with 23 tokens on the spring clock change."""
    assert world.axis.n_days == N_DAYS
    assert world.axis.first_day == FIRST_DAY
    assert world.token_exists[day_number(day=SPRING)].sum() == 23
    assert world.token_exists[day_number(day=SPRING) + 1].sum() == 24
    first = world.token_hour[day_number(day=date(2022, 3, 29)), 0]
    assert first == hour_stamp_of(instant=utc(day=date(2022, 3, 28), hour=23))  # BST midnight


def test_origin_cutoff_and_permitted_run_are_the_day_before(world: World) -> None:
    """Target day D has its origin at 09:00 UTC on D - 1, its cutoff an hour earlier, run D - 1."""
    target = day_number(day=date(2022, 3, 20))
    assert world.origin_hour[target] == hour_stamp_of(instant=utc(day=date(2022, 3, 19), hour=9))
    assert world.cutoff_hour[target] == world.origin_hour[target] - 1
    assert world.permitted_run_hour[target] == hour_stamp_of(instant=utc(day=date(2022, 3, 19)))
    assert world.origin_hour[0] == NO_HOUR  # no target row before the first ENS day
    assert world.top_present[:, target, :24].all()
    assert not world.top_present[:, 0].any()


def test_demand_completeness_follows_the_first_publication_of_every_token(world: World) -> None:
    """The national day is complete when its last hour publishes; a GSP day at its fixed delay."""
    day = date(2022, 3, 18)
    n = day_number(day=day)
    last_hour = world.token_hour[n][world.token_exists[n]].max()
    assert world.demand_complete_second[0, n] == (last_hour + 1) * 3600
    gsp = second_stamp_of(instant=utc(day=day) + GSP_DELAY)
    # Local day 18 March is UTC; every token of the GSP group is published at the same instant.
    assert world.demand_complete_second[1, n] == gsp


def test_history_weather_reads_the_tokens_own_run_and_row_one_the_permitted_run(
    world: World,
) -> None:
    """Own runs are the 00:00 UTC run of the token's UTC date; row 1 is capped by the target's."""
    n = day_number(day=date(2022, 3, 22))
    token_day = world.token_hour[n] // 24 * 24
    assert np.array_equal(
        world.own_run[0, n][world.token_exists[n]], token_day[world.token_exists[n]]
    )
    target = n + 1
    expected = np.minimum(token_day, world.permitted_run_hour[target])
    assert np.array_equal(
        world.row1_run[0, target][world.token_exists[n]], expected[world.token_exists[n]]
    )
    assert (
        world.own_available[0, n][world.token_exists[n]]
        == (token_day[world.token_exists[n]] + 9) * 3600
    ).all()
    assert not np.isnan(world.own_weather[0, n][world.token_exists[n]]).any()
    # The synthetic weather of a token is its lead from the run, so the values name the run read.
    leads = world.token_hour[n] - world.own_run[0, n]
    assert np.allclose(
        world.own_weather[0, n, :, 0][world.token_exists[n]], leads[world.token_exists[n]]
    )


def test_the_two_series_have_their_own_day_types_and_the_lockdown_is_off(world: World) -> None:
    """21 March is a bank holiday for England and Wales, and no lockdown covers March 2022."""
    n = day_number(day=date(2022, 3, 21))
    assert world.day_type[0, n] == 7
    assert world.day_type[0, n + 1] == 8
    assert not world.lockdown.any()
    assert world.top.shape[:2] == (2, N_DAYS)
    assert world.capacity_raw[0, FIRST_TARGET + 1].tolist() == [2.0, 2.0]
    assert np.isnan(world.capacity_raw[0, 0]).all()
    assert world.target_mw[0, FIRST_TARGET + 1, 5] == 105.0


def test_the_ens_means_cache_is_rebuilt_when_the_run_files_change(tmp_path: Path) -> None:
    """The cache is current only while it holds one run for each file of `ens_hourly/`."""
    runs = tmp_path / "tables" / "ens_hourly"
    runs.mkdir(parents=True)
    cache = tmp_path / "cache.parquet"
    assert not ens_means_cache_is_current(tables=tmp_path / "tables", cache=cache)
    init = [datetime(2022, 1, 1), datetime(2022, 1, 1), datetime(2022, 1, 2)]
    pl.DataFrame({"init_time": init}).write_parquet(cache)
    for name in ("20220101T00", "20220102T00"):
        (runs / f"{name}.parquet").write_bytes(b"")
    assert ens_means_cache_is_current(tables=tmp_path / "tables", cache=cache)
    (runs / "20220103T00.parquet").write_bytes(b"")
    assert not ens_means_cache_is_current(tables=tmp_path / "tables", cache=cache)


def test_a_nan_run_does_not_shadow_an_older_valid_run() -> None:
    """A NaN value is dropped when the index is built, so the older value is read."""
    hour = datetime(2022, 1, 1)
    frame = pl.DataFrame(
        {
            "series_id": ["GB", "GB"],
            "time": [hour, hour],
            "published_at": [datetime(2022, 1, 2), datetime(2022, 1, 5)],
            "value_mw": [100.0, float("nan")],
        }
    )
    first = hour_stamp_of(instant=hour)
    index = VintageIndex.build(
        vintages=frame, series_ids=("GB",), first_hour=first, last_hour=first
    )
    value, second = index.lookup(
        series=np.array([0]),
        hours=np.array([first]),
        known_by=np.array([second_stamp_of(instant=datetime(2022, 1, 9))]),
    )
    assert value[0] == 100.0
    assert second[0] == second_stamp_of(instant=datetime(2022, 1, 2))


def test_a_publication_a_fraction_of_a_second_after_the_origin_is_not_admitted() -> None:
    """Seconds round up, so a run published 0.4 s after an origin is not at or before it."""
    hour = datetime(2022, 1, 1)
    origin = datetime(2022, 1, 2, 9)
    frame = pl.DataFrame(
        {
            "series_id": ["GB"],
            "time": [hour],
            "published_at": [origin + timedelta(milliseconds=400)],
            "value_mw": [100.0],
        }
    )
    first = hour_stamp_of(instant=hour)
    index = VintageIndex.build(
        vintages=frame, series_ids=("GB",), first_hour=first, last_hour=first
    )
    value, _ = index.lookup(
        series=np.array([0]),
        hours=np.array([first]),
        known_by=np.array([second_stamp_of(instant=origin)]),
    )
    assert np.isnan(value[0])
