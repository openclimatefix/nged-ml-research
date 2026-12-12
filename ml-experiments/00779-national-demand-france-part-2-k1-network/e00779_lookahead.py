"""Experiment 779: test that every feature row a chain reads was known at its origin.

For each origin, the test builds the rows a chain builds (`e00779_world.ens_frame`, with every
weather-table column kept) over every ENS day up to the last development month, then runs two
checks on them:

- experiment 778's `e00778_lookahead.check_frame`, row by row: a value read with a null
  provenance column fails (`provenance_pairs`), every provenance column must sit at or before its
  limit, and every ENS value must equal experiment 778's hourly ENS table for the run the row
  names. 779 replaces 778's day lag with its own, so `day_lag_end` here is 779's lag, which the
  same rule checks against the measured cutoff;
- 779's vectorised `assert_known_at_origin`, which adds the rules 778's check does not cover: the
  ENS run behind each lag hour's expected inputs, the day's mean temperature read from one run, the
  tariff colour, and the target hour after the origin.

The station rows of the station pre-training control are checked by `assert_known_at_origin` at
the 08:00 UTC origin. Each check prints its row count, one national example row, and writes
`lookahead/<origin>.json`. Any failure raises and exits non-zero.

Usage: `python e00779_lookahead.py [--smoke --year 2021]`; `--year` checks one year's rows only.
"""

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final

import polars as pl
from e00778_gate import month_bounds
from e00778_lookahead import check_frame, print_example
from e00778_settings import Origin
from e00779_gate import add_common_arguments, gate_or_smoke, input_tables, write_atomic
from e00779_settings import SETTINGS_BY_NAME, RunSettings
from e00779_world import assert_known_at_origin, build_grid, ens_frame, station_frame

GRID_MARGIN_DAYS: Final[int] = 9
"""The grid starts this many days before the first day, so every lag has an hour."""


def _grid(*, settings: RunSettings, tables: Path, first_day: datetime) -> pl.DataFrame:
    """Return the grid from `first_day` minus the lag margin to the end of the last dev month."""
    last_day = month_bounds(month=settings.country.dev_months[-1])[1]
    return build_grid(
        settings=settings,
        tables=tables,
        first=first_day - timedelta(days=GRID_MARGIN_DAYS),
        last=datetime.combine(last_day + timedelta(days=1), datetime.min.time()),
    )


def check_origin(
    *, settings: RunSettings, tables: Path, origin: Origin, year: int | None, sealed: bool = False
) -> dict[str, int]:
    """Check one origin's ENS rows (and the station rows at the first origin).

    Args:
        settings: The run settings.
        tables: Experiment 778's tables folder.
        origin: The origin.
        year: Check only this year's target days, or None for every day.
        sealed: Whether `--sealed` was given.

    Returns:
        The row count of each checked frame.
    """
    country = settings.country
    last_day = month_bounds(month=country.dev_months[-1])[1]
    first = datetime.combine(settings.ens_first_day, datetime.min.time())
    grid = _grid(settings=settings, tables=tables, first_day=first)
    frame = ens_frame(
        settings=settings, tables=tables, origin=origin, grid=grid, all_columns=True, sealed=sealed
    ).filter(pl.col("local_date") <= last_day)
    if year is not None:
        frame = frame.filter(pl.col("local_date").dt.year() == year)
    ens = pl.read_parquet(sorted((tables / "ens_hourly").glob("*.parquet")))
    checked = check_frame(settings=country, origin=origin, frame=frame, ens=ens)
    assert_known_at_origin(settings=settings, origin=origin, frame=frame, ens=True)
    print(f"Look-ahead {origin.name}: {frame.height} ENS rows pass every rule.", flush=True)
    print_example(settings=country, checked=checked)
    counts = {"ens_rows": frame.height}
    if origin.name == country.origins[0].name:
        station_first = datetime.combine(settings.station_first_day, datetime.min.time())
        station_grid = _grid(settings=settings, tables=tables, first_day=station_first)
        station = station_frame(
            settings=settings, tables=tables, origin=origin, grid=station_grid, sealed=sealed
        ).filter(pl.col("local_date") <= last_day)
        if year is not None:
            station = station.filter(pl.col("local_date").dt.year() == year)
        assert_known_at_origin(settings=settings, origin=origin, frame=station, ens=False)
        print(f"Look-ahead {origin.name}: {station.height} station rows pass.", flush=True)
        counts["station_rows"] = station.height
    return counts


def main() -> None:
    """Check both origins and write one summary per origin."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("--year", type=int, default=None, help="check one year's rows only")
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    tables = input_tables(settings=settings)
    for origin in settings.country.origins:
        counts = check_origin(
            settings=settings, tables=tables, origin=origin, year=args.year, sealed=args.sealed
        )
        write_atomic(
            path=root / "lookahead" / f"{origin.name}.json",
            text=json.dumps({"origin": origin.name, "year": args.year, **counts}, indent=1),
        )


if __name__ == "__main__":
    main()
