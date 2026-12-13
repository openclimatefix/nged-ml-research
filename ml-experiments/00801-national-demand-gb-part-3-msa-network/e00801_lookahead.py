"""Experiment 801: test that every input a chain reads, the 14-day history grid included, was known.

The test builds what a chain builds (`e00801_chain.build_frames` and `e00801_world.build_world`)
over every ENS day up to the end of the last development month, on the real tables of experiments
793 and 799, on the CPU, and runs six checks. It trains and forecasts nothing.

- **The target row.** Experiment 799's `known_at_origin_rules`, row by row, on every row of the
  09:00 UTC origin (a null provenance column beside a value fails, and every provenance column sits
  at or before its limit).
- **The history rows of the arms' draws.** For every series and for the target days of the test
  (the first `FOLD_DAYS` days of every development month, which is each fold's first week, and
  every `SAMPLE_EVERY`-th day of the whole range), the rows of `recent` (arms `m` and `k`) and
  `placebo_keep_day_and_week` (arm `q`) are drawn, and `assert_history_known` checks every history
  token: the weather's run is on record, no newer than the origin permits, and committed by the
  origin, the lead is inside the table, every visible demand token ends at or before the measured
  cutoff, was published at or before the sample's origin, and lies outside the lockdown windows, the
  cutoff lies before the origin, and every history day is before the target day. The GSP groups'
  hidden rows are among the samples.
- **The history weather values.** For a random sample of history tokens (own-day rows and row 1),
  the value in the world equals experiment 793's hourly ENS file of the run the world names for
  the token (read from the file, not from the cache the world reads).
- **The vintage lookup.** For a random sample of history tokens, the dense lookup of
  `VintageIndex` returns the value and the publication time of experiment 799's `vintage_lookup`
  (a polars asof join) at the sample's origin.
- **A poison test of the history inputs.** For each target day, every vintage value published
  after the day's origin, every value of an hour that ends after the day's cutoff, and the weather
  of every day on or after the target day, is replaced by 10^9 in a copy of the world. The history
  inputs (`history_inputs`) of every sample of that day must be unchanged.
- **The placebo window.** Every drawn placebo age lies in 16 to 366 days before the target day,
  ages 1 and 7 sit in rows 1 and 7 of arm `q`, and no drawn placebo row is a lockdown day, a day
  with incomplete weather, or a day with a demand token still unpublished at the sample's origin.

It also prints the distribution of the first fully visible history row, for the national series
and for the GSP groups, because a GSP group's settlement runs arrive 3.1 days or more after the
hour (median 5.7 days), so its newest rows are partly hidden. The script prints one example
sample and writes `lookahead/09utc.json` under the output root. The file records `limit_months`
(none for the full range) and `lookahead_fingerprint` of the gate, which the launcher compares with
the code on disk: a partial run, or a run before an edit to the world, the settings, or this
script, does not clear a stage. Any failure raises and exits non-zero.

Usage: `python e00801_lookahead.py [--smoke] [--limit-months 3]`; `--limit-months` keeps only the
first months, for a quick run.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from e00778_gate import month_bounds
from e00799_gate import write_atomic
from e00799_settings import NATIONAL_SERIES_ID
from e00799_world import (
    LAG_WEATHER_COLUMNS,
    add_lag_weather_init,
    known_at_origin_rules,
    layout_for,
    read_rows,
    vintage_lookup,
    violation_counts,
)
from e00801_gate import (
    add_common_arguments,
    input_tables,
    lookahead_fingerprint,
    output_root,
    reference_root,
)
from e00801_settings import KEPT_PLACEBO_AGES, SETTINGS_BY_NAME, HistoryDrawType, MsaSettings
from e00801_world import (
    NO_HOUR,
    NO_SECOND,
    SECONDS_PER_HOUR,
    VintageIndex,
    World,
    assert_history_known,
    build_frames,
    build_world,
    first_fully_visible_row,
    history_ages,
    history_index,
    history_inputs,
    hour_of,
    second_stamp,
)

DRAWS: Final[tuple[HistoryDrawType, ...]] = ("recent", "placebo_keep_day_and_week")
FOLD_DAYS: Final[int] = 7
"""The first days of every development month that the history check always covers."""
SAMPLE_EVERY: Final[int] = 11
"""The history check also covers every this-many-th target day of the whole range."""
VALUE_SAMPLE: Final[int] = 2_000
"""History weather tokens of each kind (own-day and row 1) compared with the ENS files."""
LOOKUP_SAMPLE: Final[int] = 20_000
"""History tokens whose dense vintage lookup is compared with the polars asof join."""
VALUE_TOLERANCE: Final[float] = 1e-4
"""The largest relative difference allowed between a world value and the ENS file's value."""
POISON_VALUE: Final[float] = 1e9
LOOKAHEAD_SEED: Final[int] = 801
EXIT_VIOLATION: Final[int] = 1


def check_target_rows(*, settings: MsaSettings, limit_months: int | None) -> int:
    """Apply experiment 799's origin rules to every row of the 09:00 UTC origin.

    Args:
        settings: The run settings.
        limit_months: Keep only the rows of the first months, or None.

    Returns:
        The number of rows checked.

    Raises:
        AssertionError: If a row fails a rule.
    """
    base = settings.base
    stored = read_rows(settings=base, root=reference_root(), origin=settings.origin)
    last = month_bounds(month=base.country.dev_months[-1])[1]
    rows = stored.filter(pl.col("local_date") <= last)
    if limit_months is not None:
        rows = rows.filter(
            pl.col("local_date") <= month_bounds(month=base.country.dev_months[limit_months - 1])[1]
        )
    rows = add_lag_weather_init(rows=rows.drop(*LAG_WEATHER_COLUMNS, strict=False))
    failed = violation_counts(
        rows=rows, rules=known_at_origin_rules(settings=base, origin=settings.origin)
    )
    if failed:
        msg = f"target rows read values not known at the origin: {failed}"
        raise AssertionError(msg)
    print(f"Look-ahead: {rows.height} target rows pass every rule of experiment 799.", flush=True)
    return rows.height


def chosen_days(*, world: World, limit_months: int | None, settings: MsaSettings) -> np.ndarray:
    """Return the target day numbers the history check covers.

    Args:
        world: The world.
        limit_months: Keep only the first months, or None.
        settings: The run settings.

    Returns:
        The first `FOLD_DAYS` days of every development month and every `SAMPLE_EVERY`-th day with
        an ENS row, ascending.
    """
    months = settings.base.country.dev_months
    kept = months[:limit_months] if limit_months is not None else months
    present = np.nonzero(world.top_present.any(axis=(0, 2)))[0]
    last = month_bounds(month=kept[-1])[1]
    present = present[[world.axis.day(number=int(n)) <= last for n in present]]
    days = {int(n) for n in present[::SAMPLE_EVERY]}
    available = set(present.tolist())
    for month in kept:
        first = world.axis.number(day=month_bounds(month=month)[0])
        days |= {first + k for k in range(FOLD_DAYS) if first + k in available}
    return np.array(sorted(days), dtype=np.int64)


def target_samples(*, world: World, days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the series and day of every sample with an ENS target row on the chosen days.

    Args:
        world: The world.
        days: The chosen target day numbers.

    Returns:
        (N,) series indices and (N,) day numbers.
    """
    series, day = np.nonzero(world.top_present.any(axis=-1))
    keep = np.isin(day, days)
    return series[keep].astype(np.int64), day[keep].astype(np.int64)


def check_placebo_window(
    *,
    settings: MsaSettings,
    world: World,
    ages: np.ndarray,
    series: np.ndarray,
    day: np.ndarray,
    draw: HistoryDrawType,
) -> int:
    """Check the placebo window, the kept rows, and that no drawn row is an unusable day.

    Args:
        settings: The run settings.
        world: The world.
        ages: (N, 14) the ages of one draw, -1 where absent.
        series: (N,) each sample's series index.
        day: (N,) each sample's target day number.
        draw: The draw.

    Returns:
        The number of drawn ages checked.

    Raises:
        AssertionError: If an age lies outside the window, a kept row moved, an age repeats, or a
            drawn day is a lockdown day, has incomplete weather, or had a demand token still
            unpublished at the sample's origin.
    """
    if draw == "recent":
        if not (ages == np.arange(1, 15)[None]).all():
            msg = "the recent draw's ages are not 1 to 14"
            raise AssertionError(msg)
        return 0
    drawn = np.ones_like(ages, dtype=bool)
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
    drawn_at = drawn & (ages >= 0)
    sample, row = np.nonzero(drawn_at)
    history_day = day[sample] - ages[sample, row]
    unusable = {
        "a lockdown day": world.lockdown[history_day],
        "a day with incomplete weather": ~world.own_weather_ok()[series[sample], history_day],
        "a day with a demand token unpublished at the origin": (
            world.demand_complete_second[series[sample], history_day]
            > world.origin_hour[day[sample]] * SECONDS_PER_HOUR
        ),
    }
    for label, mask in unusable.items():
        if mask.any():
            msg = f"{int(mask.sum())} drawn placebo rows are {label}"
            raise AssertionError(msg)
    repeats = sum(len(row[row >= 0]) != len(np.unique(row[row >= 0])) for row in ages)
    if repeats:
        msg = f"{repeats} samples draw an age twice"
        raise AssertionError(msg)
    return int(values.size)


def check_weather_values(*, settings: MsaSettings, world: World) -> int:
    """Compare a random sample of history weather tokens with experiment 793's ENS files.

    Args:
        settings: The run settings.
        world: The world.

    Returns:
        The number of tokens compared.

    Raises:
        AssertionError: If a value differs from the file's value at the run the world names.
    """
    folder = input_tables(settings=settings) / "ens_hourly"
    rng = np.random.default_rng(LOOKAHEAD_SEED)
    compared = 0
    columns = list(world.weather_columns)
    for name, values, runs, shift in (
        ("own-day", world.own_weather, world.own_run, 0),
        ("row 1", world.row1_weather, world.row1_run, 1),
    ):
        s, d, c = np.nonzero(runs != NO_HOUR)
        pick = rng.choice(len(s), size=min(VALUE_SAMPLE, len(s)), replace=False)
        s, d, c = s[pick], d[pick], c[pick]
        token = world.token_hour[d - shift, c]
        worst = 0.0
        for run in np.unique(runs[s, d, c]):
            at = runs[s, d, c] == run
            frame = pl.read_parquet(folder / f"{hour_of(stamp=int(run)):%Y%m%dT%H}.parquet")
            keys = pl.DataFrame(
                {
                    "series_id": np.array(world.series_ids)[s[at]],
                    "valid_time": [hour_of(stamp=int(h)) for h in token[at]],
                    "k": np.arange(int(at.sum())),
                }
            ).cast({"valid_time": pl.Datetime("us")})
            table = keys.join(frame, on=["series_id", "valid_time"], how="left").sort("k")
            expected = table.select(columns).to_numpy().astype(np.float64)
            got = values[s[at], d[at], c[at]].astype(np.float64)
            if (np.isnan(expected) != np.isnan(got)).any():
                msg = f"{name} history weather is null where the ENS file is not, or the reverse"
                raise AssertionError(msg)
            both = ~np.isnan(expected) & ~np.isnan(got)
            scale = np.maximum(np.abs(expected), 1.0)
            if both.any():
                worst = max(worst, float((np.abs(got - expected) / scale)[both].max()))
        if worst > VALUE_TOLERANCE:
            msg = f"{name} history weather differs from the ENS files by {worst:.2e}"
            raise AssertionError(msg)
        compared += len(s)
        print(f"  {name} weather: {len(s)} tokens equal the ENS files (worst {worst:.1e}).")
    return compared


def check_vintage_lookup(
    *, world: World, vintages: pl.DataFrame, series: np.ndarray, day: np.ndarray
) -> int:
    """Compare the dense vintage lookup with experiment 799's polars asof join.

    Args:
        world: The world.
        vintages: Experiment 799's vintages table.
        series: (N,) the samples' series.
        day: (N,) the samples' target days.

    Returns:
        The number of tokens compared.

    Raises:
        AssertionError: If a value or a publication time differs.
    """
    rng = np.random.default_rng(LOOKAHEAD_SEED)
    pick = rng.integers(0, len(series), size=LOOKUP_SAMPLE)
    s, d = series[pick], day[pick]
    age = rng.integers(1, 15, size=LOOKUP_SAMPLE)
    column = rng.integers(0, 24, size=LOOKUP_SAMPLE)
    hist = np.clip(d - age, 0, None)
    hours = world.token_hour[hist, column]
    keep = world.token_exists[hist, column]
    s, d, hours = s[keep], d[keep], hours[keep]
    known = world.origin_hour[d] * SECONDS_PER_HOUR
    value, second = world.vintages.lookup(series=s, hours=hours, known_by=known)
    wanted = pl.DataFrame(
        {
            "series_id": np.array(world.series_ids)[s],
            "lag_time": [hour_of(stamp=int(h)) for h in hours],
            "known_by": [hour_of(stamp=int(k // SECONDS_PER_HOUR)) for k in known],
            "k": np.arange(len(s)),
        }
    ).cast({"lag_time": pl.Datetime("us"), "known_by": pl.Datetime("us")})
    reference = vintage_lookup(wanted=wanted, vintages=vintages).sort("k")
    expected = reference["value_mw"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    published = (
        reference.select(second_stamp(times=pl.col("lag_published_at")).fill_null(NO_SECOND))[
            "lag_published_at"
        ]
        .to_numpy()
        .astype(np.int64)
    )
    if not np.allclose(value, expected, equal_nan=True, rtol=1e-5):
        msg = "the dense vintage lookup differs from experiment 799's polars asof join in a value"
        raise AssertionError(msg)
    found = ~np.isnan(expected)
    if not np.array_equal(second[found], published[found]):
        msg = "the dense vintage lookup differs from the polars asof join in a publication time"
        raise AssertionError(msg)
    print(f"  vintage lookup: {len(s)} tokens equal the polars asof join.")
    return len(s)


def poisoned(*, world: World, target: int) -> World:
    """Return a copy of the world with every value a sample of `target` must not read poisoned.

    Args:
        world: The world.
        target: The target day number.

    Returns:
        The copy: vintage values published after the day's origin, vintage values of hours that
        end after its cutoff, and the weather of days on or after `target` hold `POISON_VALUE`.
    """
    vintages = world.vintages
    hour = vintages.first_hour + np.arange(vintages.published.shape[1])
    late_publication = vintages.published > world.origin_hour[target] * SECONDS_PER_HOUR
    late_hour = (hour + 1 > world.cutoff_hour[target])[None, :, None]
    value = np.where(late_publication | late_hour, POISON_VALUE, vintages.value)
    own_weather = world.own_weather.copy()
    own_pair = world.own_pair.copy()
    own_weather[:, target:] = POISON_VALUE
    own_pair[:, target:] = POISON_VALUE
    return replace(
        world,
        vintages=VintageIndex(
            first_hour=vintages.first_hour,
            published=vintages.published,
            value=value.astype(np.float32),
        ),
        own_weather=own_weather,
        own_pair=own_pair,
    )


def check_poison(
    *,
    settings: MsaSettings,
    world: World,
    series: np.ndarray,
    day: np.ndarray,
    draw: HistoryDrawType,
) -> int:
    """Check that no history input changes when every value a sample must not read is poisoned.

    Args:
        settings: The run settings.
        world: The world.
        series: (N,) the samples' series.
        day: (N,) the samples' target days.
        draw: The history draw.

    Returns:
        The number of samples checked.

    Raises:
        AssertionError: If a poisoned value reaches a history input.
    """
    for target in np.unique(day):
        at = day == target
        s, d = series[at], day[at]
        ages = history_ages(settings=settings, world=world, draw=draw, series=s, day=d)
        index = history_index(world=world, series=s, day=d, ages=ages)
        clean = history_inputs(world=world, series=s, day=d, index=index)
        dirty_world = poisoned(world=world, target=int(target))
        dirty_index = history_index(world=dirty_world, series=s, day=d, ages=ages)
        dirty = history_inputs(world=dirty_world, series=s, day=d, index=dirty_index)
        if not np.array_equal(index.visible, dirty_index.visible):
            msg = f"poison changed the visible tokens on {world.axis.day(number=int(target))}"
            raise AssertionError(msg)
        for clean_part, dirty_part in zip(clean, dirty, strict=True):
            if not np.array_equal(clean_part, dirty_part):
                when = world.axis.day(number=int(target))
                msg = f"a poisoned value reached a history input on {when} ({draw})"
                raise AssertionError(msg)
    return len(series)


def visibility_report(
    *, world: World, series: np.ndarray, first: np.ndarray
) -> dict[str, dict[str, int]]:
    """Return the distribution of the first fully visible history row by series group.

    Args:
        world: The world.
        series: (N,) the samples' series.
        first: (N,) `first_fully_visible_row` of each sample.

    Returns:
        For `gb` and `gsp`, each first row (0 where no row is fully visible) mapped to its count.
    """
    national = series == world.series_ids.index(NATIONAL_SERIES_ID)
    report: dict[str, dict[str, int]] = {}
    for group, mask in (("gb", national), ("gsp", ~national)):
        values, counts = np.unique(first[mask], return_counts=True)
        report[group] = {str(int(v)): int(c) for v, c in zip(values, counts, strict=True)}
    return report


def print_example_sample(*, world: World, settings: MsaSettings, series_id: str) -> None:
    """Print one sample's ages, the runs behind rows 1 and 2, the cutoff, and the origin."""
    k = world.series_ids.index(series_id)
    days = np.nonzero(world.top_present[k].any(axis=-1))[0]
    target = int(days[len(days) // 2])
    ages = history_ages(
        settings=settings,
        world=world,
        draw="placebo_keep_day_and_week",
        series=np.array([k]),
        day=np.array([target]),
    )
    index = history_index(world=world, series=np.array([k]), day=np.array([target]), ages=ages)

    def show(stamp: int) -> str:
        return "none" if stamp == NO_HOUR else hour_of(stamp=int(stamp)).isoformat()

    print(f"  Example: {series_id} target day {world.axis.day(number=target)}")
    print(f"    origin {show(world.origin_hour[target])}, cutoff {show(world.cutoff_hour[target])}")
    print(f"    arm q ages {ages[0].tolist()}")
    print(f"    row 1 runs by column {[show(r) for r in world.row1_run[k, target, ::6]]}")
    print(f"    row 2 runs by column {[show(r) for r in world.own_run[k, target - 2, ::6]]}")
    print(f"    visible tokens per row {index.visible[0].sum(axis=-1).tolist()}")


def check_all(*, settings: MsaSettings, root: Path, limit_months: int | None) -> dict[str, object]:
    """Run every check on the real tables.

    Args:
        settings: The run settings.
        root: This experiment's output root, which holds the ENS-means cache.
        limit_months: Keep only the first months, or None.

    Returns:
        The counts of each check and the visibility distribution.
    """
    base = settings.base
    counts: dict[str, object] = {
        "target_rows": check_target_rows(settings=settings, limit_months=limit_months)
    }
    arm = settings.arm(name="m")
    last_month = base.country.dev_months[-1]
    frames = build_frames(settings=settings, arm=arm, month=last_month, root=root, sealed=False)
    layout = layout_for(settings=base, arm=arm.as_k1_arm(), step=arm.steps[-1])
    world = build_world(
        settings=settings,
        grid=frames.grid,
        ens_rows=frames.ens,
        layout=layout,
        ens_means=frames.ens_means,
        vintages=frames.vintages,
        commit=frames.commit,
        holidays=frames.holidays,
    )
    days = chosen_days(world=world, limit_months=limit_months, settings=settings)
    series, day = target_samples(world=world, days=days)
    counts["target_days"] = len(days)
    counts["samples"] = len(series)
    visibility: dict[str, dict[str, dict[str, int]]] = {}
    for draw in DRAWS:
        ages = history_ages(settings=settings, world=world, draw=draw, series=series, day=day)
        counts[f"{draw}_placebo_ages"] = check_placebo_window(
            settings=settings, world=world, ages=ages, series=series, day=day, draw=draw
        )
        index = history_index(world=world, series=series, day=day, ages=ages)
        checked = assert_history_known(world=world, series=series, day=day, index=index)
        counts |= {f"{draw}_{name}": value for name, value in checked.items()}
        counts[f"{draw}_absent_rows"] = int((~index.row_exists).sum())
        visibility[draw] = visibility_report(
            world=world, series=series, first=first_fully_visible_row(world=world, index=index)
        )
        counts[f"{draw}_poison_samples"] = check_poison(
            settings=settings, world=world, series=series, day=day, draw=draw
        )
        print(
            f"Look-ahead {draw}: {checked['history_tokens']} history tokens and "
            f"{checked['visible_demand_tokens']} visible demand tokens pass; the poison test "
            "passes.",
            flush=True,
        )
        print(f"  first fully visible row, {draw}: {json.dumps(visibility[draw])}", flush=True)
    counts["weather_values_compared"] = check_weather_values(settings=settings, world=world)
    counts["vintage_lookups_compared"] = check_vintage_lookup(
        world=world, vintages=frames.vintages, series=series, day=day
    )
    print_example_sample(world=world, settings=settings, series_id=NATIONAL_SERIES_ID)
    print_example_sample(world=world, settings=settings, series_id=world.series_ids[1])
    return {**counts, "first_fully_visible_row": visibility}


def main() -> None:
    """Run every check and write the summary; exit non-zero on a failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument(
        "--limit-months", type=int, default=None, help="check the first months only"
    )
    args = parser.parse_args()
    if args.sealed:
        parser.error("the look-ahead test reads the development months only")
    settings = SETTINGS_BY_NAME[args.country]
    root = output_root(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    report = check_all(settings=settings, root=root, limit_months=args.limit_months)
    write_atomic(
        path=root / "lookahead" / f"{settings.origin.name}.json",
        text=json.dumps(
            {
                "origin": settings.origin.name,
                "limit_months": args.limit_months,
                "fingerprint": lookahead_fingerprint(),
                **report,
            },
            indent=1,
        )
        + "\n",
    )
    print("Look-ahead check passed.", flush=True)


if __name__ == "__main__":
    main()
