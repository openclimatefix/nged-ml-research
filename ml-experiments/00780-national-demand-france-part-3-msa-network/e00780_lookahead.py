"""Experiment 780: test that every input a chain reads, the 14-day history grid included, was known.

For each origin an arm uses, the test builds what a chain builds (`e00780_chain.build_frames` and
`e00780_world.build_world`) over every ENS day up to the end of the last development month, and
runs five checks:

- **The target row.** Experiment 778's `check_frame`, row by row, on experiment 779's ENS rows
  with every weather-table column kept (a null provenance column fails, every provenance column sits
  at or before its limit, and every ENS value equals 778's hourly ENS table for the run the row
  names), then 779's `assert_known_at_origin` (the lag runs, the day's mean temperature, the tariff
  colour, and the target hour after the origin).
- **The history rows of every arm's draw.** For every series and target day with an ENS row, the
  rows of `recent` (arms `m` and `k`), `placebo_keep_day_and_week` (arm `q`), and `placebo_all`
  (arm `p`) are drawn, and `assert_history_known` checks every history token: the weather's run is
  on record, no newer than the origin permits, and published by the origin, the lead is inside the
  table, every visible demand token ends at or before the measured cutoff, the cutoff lies before
  the origin, and every history day is before the target day.
- **The history weather values.** For a random sample of history tokens (own-day rows and row 1),
  the value in the world equals experiment 778's hourly ENS table at the run and valid time the
  world names for the token, so the check above checks the run that was really read.
- **A poison test of the history demand.** Every demand value whose hour ends after a target day's
  cutoff, and every value on or after the target day, is replaced by 10^9 MW in a copy of the
  world. The history inputs (`history_inputs`) of every sample must be unchanged.
- **The placebo window.** Every drawn placebo age lies in 16 to 366 days before the target day,
  and ages 1 and 7 sit in rows 1 and 7 of arm `q`.

Each origin prints its counts and one example sample (its target day, ages, the run behind row 1
and row 2, the cutoff, and the origin), and writes `lookahead/<origin>.json`. Any failure raises
and exits non-zero.

Usage: `python e00780_lookahead.py [--smoke] [--year 2021]`; `--year` checks one year's target days.
"""

import argparse
import json
from dataclasses import replace
from datetime import date, datetime, timedelta
from typing import Final

import numpy as np
import polars as pl
from e00778_gate import month_bounds
from e00778_lookahead import check_frame, print_example
from e00778_settings import Origin
from e00779_gate import write_atomic
from e00779_world import assert_known_at_origin, build_grid, ens_frame, layout_for
from e00780_chain import build_frames
from e00780_gate import add_common_arguments, gate_or_smoke, input_tables
from e00780_settings import KEPT_PLACEBO_AGES, SETTINGS_BY_NAME, HistoryDrawType, MsaSettings
from e00780_world import (
    NO_HOUR,
    World,
    assert_history_known,
    build_world,
    history_ages,
    history_index,
    history_inputs,
    hour_of,
    read_ens,
)

DRAWS: Final[tuple[HistoryDrawType, ...]] = ("recent", "placebo_keep_day_and_week", "placebo_all")
VALUE_SAMPLE: Final[int] = 20_000
"""History tokens of each kind (own-day and row 1) whose weather is compared with the ENS table."""
VALUE_TOLERANCE: Final[float] = 1e-4
"""The largest relative difference allowed between a world value and the ENS table's value."""
POISON_MW: Final[float] = 1e9
CHUNK: Final[int] = 4096
"""Samples per chunk of the poison test, to bound memory."""
LOOKAHEAD_SEED: Final[int] = 780
GRID_MARGIN_DAYS: Final[int] = 9
"""The target-row grid starts this many days before the first ENS day, as experiment 779's does."""


def check_target_rows(
    *, settings: MsaSettings, origin: Origin, last_month: str, year: int | None
) -> int:
    """Run 778's row check and 779's origin check on the ENS target rows; return the row count.

    Args:
        settings: The run settings.
        origin: The origin.
        last_month: The last month checked, `YYYY-MM`.
        year: Check only this year's target days, or None.

    Returns:
        The number of ENS rows checked.
    """
    base = settings.base
    tables = input_tables(settings=settings)
    last_day = month_bounds(month=last_month)[1]
    grid = build_grid(
        settings=base,
        tables=tables,
        first=_midnight(day=base.ens_first_day - timedelta(days=GRID_MARGIN_DAYS)),
        last=_midnight(day=last_day + timedelta(days=1)),
    )
    frame = ens_frame(settings=base, tables=tables, origin=origin, grid=grid, all_columns=True)
    frame = frame.filter(pl.col("local_date") <= last_day)
    if year is not None:
        frame = frame.filter(pl.col("local_date").dt.year() == year)
    ens = pl.read_parquet(sorted((tables / "ens_hourly").glob("*.parquet")))
    checked = check_frame(settings=settings.country, origin=origin, frame=frame, ens=ens)
    assert_known_at_origin(settings=base, origin=origin, frame=frame, ens=True)
    print(f"Look-ahead {origin.name}: {frame.height} ENS target rows pass every rule.", flush=True)
    print_example(settings=settings.country, checked=checked)
    return frame.height


def _midnight(*, day: date) -> datetime:
    """Return 00:00 of a date as a naive datetime."""
    return datetime.combine(day, datetime.min.time())


def target_samples(*, world: World, year: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Return the series and day of every sample with an ENS target row.

    Args:
        world: The world.
        year: Keep only this year's target days, or None.

    Returns:
        (N,) series indices and (N,) day numbers.
    """
    series, day = np.nonzero(world.top_present.any(axis=-1))
    if year is not None:
        keep = np.array([world.axis.day(number=int(d)).year == year for d in day], dtype=bool)
        series, day = series[keep], day[keep]
    return series.astype(np.int64), day.astype(np.int64)


def check_placebo_window(*, settings: MsaSettings, ages: np.ndarray, draw: HistoryDrawType) -> int:
    """Check that every drawn age lies in the placebo window and that `q` keeps rows 1 and 7.

    Args:
        settings: The run settings.
        ages: (N, 14) the ages of one draw, -1 where absent.
        draw: The draw.

    Returns:
        The number of drawn ages checked.

    Raises:
        AssertionError: If an age lies outside the window, or a kept row moved.
    """
    if draw == "recent":
        if not (ages == np.arange(1, 15)[None]).all():
            msg = "the recent draw's ages are not 1 to 14"
            raise AssertionError(msg)
        return 0
    drawn = np.ones_like(ages, dtype=bool)
    if draw == "placebo_keep_day_and_week":
        for age in KEPT_PLACEBO_AGES:
            if not (ages[:, age - 1] == age).all():
                msg = f"arm q's row {age} does not hold age {age}"
                raise AssertionError(msg)
            drawn[:, age - 1] = False
    values = ages[drawn & (ages >= 0)]
    if values.size and (
        values.min() < settings.placebo_min_age or values.max() > settings.placebo_max_age
    ):
        msg = f"placebo ages {values.min()} to {values.max()} leave the window"
        raise AssertionError(msg)
    repeats = sum(len(row[row >= 0]) != len(np.unique(row[row >= 0])) for row in ages)
    if repeats:
        msg = f"{repeats} samples draw an age twice"
        raise AssertionError(msg)
    return int(values.size)


def check_weather_values(*, settings: MsaSettings, world: World) -> int:
    """Compare a random sample of history weather tokens with experiment 778's ENS table.

    Args:
        settings: The run settings.
        world: The world.

    Returns:
        The number of tokens compared.

    Raises:
        AssertionError: If a value differs from the table's value at the run the world names.
    """
    ens = read_ens(
        tables=input_tables(settings=settings),
        columns=world.weather_columns,
        country=settings.country,
        sealed=False,
    ).drop("lead_hours")
    rng = np.random.default_rng(LOOKAHEAD_SEED)
    compared = 0
    for name, values, runs, shift in (
        ("own-day", world.own_weather, world.own_run, 0),
        ("row 1", world.row1_weather, world.row1_run, 1),
    ):
        s, d, c = np.nonzero(runs != NO_HOUR)
        pick = rng.choice(len(s), size=min(VALUE_SAMPLE, len(s)), replace=False)
        s, d, c = s[pick], d[pick], c[pick]
        token = world.token_hour[d - shift, c]
        keys = pl.DataFrame(
            {
                "series_id": np.array(world.series_ids)[s],
                "init_time": runs[s, d, c] * 3600,
                "valid_time": token * 3600,
                "k": np.arange(len(s)),
            }
        ).with_columns(
            init_time=pl.from_epoch("init_time", time_unit="s").cast(pl.Datetime("us")),
            valid_time=pl.from_epoch("valid_time", time_unit="s").cast(pl.Datetime("us")),
        )
        table = keys.join(ens, on=["series_id", "init_time", "valid_time"], how="left").sort("k")
        expected = table.select(world.weather_columns).to_numpy().astype(np.float64)
        got = values[s, d, c].astype(np.float64)
        both = ~np.isnan(expected) & ~np.isnan(got)
        if (np.isnan(expected) != np.isnan(got)).any():
            msg = f"{name} history weather is null where the ENS table is not, or the reverse"
            raise AssertionError(msg)
        scale = np.maximum(np.abs(expected), 1.0)
        worst = float((np.abs(got - expected) / scale)[both].max()) if both.any() else 0.0
        if worst > VALUE_TOLERANCE:
            msg = f"{name} history weather differs from the ENS table by {worst:.2e}"
            raise AssertionError(msg)
        compared += len(s)
        print(f"  {name} weather: {len(s)} tokens equal the ENS table (worst {worst:.1e}).")
    return compared


def check_poison(
    *,
    world: World,
    series: np.ndarray,
    day: np.ndarray,
    draw: HistoryDrawType,
    settings: MsaSettings,
) -> int:
    """Check that no history input changes when every value a sample must not read is poisoned.

    For each target day, every demand hour that ends after the day's cutoff, and every hour on or
    after the target day, is set to `POISON_MW` in a copy of the world, and the history inputs of
    that day's samples are compared with the unpoisoned inputs.

    Args:
        world: The world.
        series: (N,) the samples' series.
        day: (N,) the samples' target days.
        draw: The history draw.
        settings: The run settings.

    Returns:
        The number of samples checked.

    Raises:
        AssertionError: If a poisoned value reaches a history input.
    """
    copy = replace(world, demand_mw=world.demand_mw.copy())
    ends = world.token_hour + 1
    for target in np.unique(day):
        at = day == target
        s, d = series[at], day[at]
        ages = history_ages(settings=settings, world=world, draw=draw, series=s, day=d)
        index = history_index(world=world, series=s, day=d, ages=ages)
        clean = history_inputs(world=world, series=s, day=d, index=index)
        late = (ends > world.cutoff_hour[target]) & world.token_exists
        late[target:] = True
        copy.demand_mw[:] = world.demand_mw
        copy.demand_mw[:, late] = POISON_MW
        dirty = history_inputs(world=copy, series=s, day=d, index=index)
        for clean_part, dirty_part in zip(clean, dirty, strict=True):
            if not np.array_equal(clean_part, dirty_part):
                when = world.axis.day(number=int(target))
                msg = f"a poisoned demand value reached a history input on {when} ({draw})"
                raise AssertionError(msg)
    return len(series)


def print_example_sample(*, world: World, settings: MsaSettings) -> None:
    """Print one national sample's ages, row 1 and row 2 runs, cutoff, and origin."""
    national = world.series_ids.index(settings.country.national_series_id)
    days = np.nonzero(world.top_present[national].any(axis=-1))[0]
    target = int(days[len(days) // 2])
    ages = history_ages(
        settings=settings,
        world=world,
        draw="placebo_keep_day_and_week",
        series=np.array([national]),
        day=np.array([target]),
    )
    index = history_index(
        world=world, series=np.array([national]), day=np.array([target]), ages=ages
    )

    def show(stamp: int) -> str:
        return "none" if stamp == NO_HOUR else hour_of(stamp=int(stamp)).isoformat()

    print(f"  Example: national target day {world.axis.day(number=target)}")
    print(f"    origin {show(world.origin_hour[target])}, cutoff {show(world.cutoff_hour[target])}")
    print(f"    arm q ages {ages[0].tolist()}")
    print(f"    row 1 runs by column {[show(r) for r in world.row1_run[national, target, ::6]]}")
    print(f"    row 2 runs by column {[show(r) for r in world.own_run[national, target - 2, ::6]]}")
    visible = index.visible[0, 0]
    last = int(np.nonzero(visible)[0].max()) if visible.any() else -1
    print(f"    row 1 visible demand to column {last} of 24")


def check_origin(*, settings: MsaSettings, origin: Origin, year: int | None) -> dict[str, int]:
    """Run every check at one origin.

    Args:
        settings: The run settings.
        origin: The origin.
        year: Check only this year's target days, or None.

    Returns:
        The counts of each check.
    """
    last_month = settings.country.dev_months[-1]
    counts: dict[str, int] = {
        "ens_rows": check_target_rows(
            settings=settings, origin=origin, last_month=last_month, year=year
        )
    }
    arm = next(arm for arm in settings.arms if arm.origin == origin.name and arm.draw == "recent")
    grid, ens = build_frames(settings=settings, arm=arm, month=last_month, sealed=False)
    layout = layout_for(settings=settings.base, arm=arm.as_k1_arm(), step=arm.steps[-1])
    world = build_world(
        settings=settings,
        tables=input_tables(settings=settings),
        origin=origin,
        grid=grid,
        ens_rows=ens,
        layout=layout,
    )
    series, day = target_samples(world=world, year=year)
    counts["samples"] = len(series)
    for draw in DRAWS:
        ages = history_ages(settings=settings, world=world, draw=draw, series=series, day=day)
        counts[f"{draw}_placebo_ages"] = check_placebo_window(
            settings=settings, ages=ages, draw=draw
        )
        index = history_index(world=world, series=series, day=day, ages=ages)
        checked = assert_history_known(world=world, series=series, day=day, index=index)
        counts |= {f"{draw}_{name}": value for name, value in checked.items()}
        counts[f"{draw}_absent_rows"] = int((~index.row_exists).sum())
        counts[f"{draw}_poison_samples"] = check_poison(
            world=world, series=series, day=day, draw=draw, settings=settings
        )
        print(
            f"Look-ahead {origin.name} {draw}: {checked['history_tokens']} history tokens and "
            f"{checked['visible_demand_tokens']} visible demand tokens pass; the poison test "
            "passes.",
            flush=True,
        )
    counts["weather_values_compared"] = check_weather_values(settings=settings, world=world)
    print_example_sample(world=world, settings=settings)
    return counts


def main() -> None:
    """Check every origin an arm uses and write one summary per origin."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("--year", type=int, default=None, help="check one year's target days only")
    args = parser.parse_args()
    if args.sealed:
        parser.error("the look-ahead test reads the development months only")
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    for name in sorted({arm.origin for arm in settings.arms}):
        origin = settings.country.origin(name=name)
        counts = check_origin(settings=settings, origin=origin, year=args.year)
        write_atomic(
            path=root / "lookahead" / f"{origin.name}.json",
            text=json.dumps({"origin": origin.name, "year": args.year, **counts}, indent=1),
        )


if __name__ == "__main__":
    main()
