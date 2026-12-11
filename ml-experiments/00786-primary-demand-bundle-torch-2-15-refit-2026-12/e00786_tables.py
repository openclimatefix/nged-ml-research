# ruff: noqa: D103, E501
"""Experiment 786 (copy of experiment 774's script): build the per-Primary weather-column tables to 2026-12-07.

Usage: python e00786_tables.py {cams|trailing|drop}

- `cams`: write `work/cams_demand_points_extended.parquet`, every published CAMS demand-point file
  plus this experiment's 2026-11-01 to 2026-12-02 window (experiment 667 combined the published files
  the same way).
- `trailing`: experiment 667's `build` (experiment 437's `site_table`) over the extended summaries,
  with the grid extended to 2026-12-31; writes `inputs/trailing437/<site>.parquet`.
- `drop`: experiment 704's arm B tables: experiment 786's table with both previous-day CAMS columns
  set to 0.0, written to `inputs/trailing437_drop/`.
"""

import sys
from datetime import UTC, datetime

import e00437_features as f437  # ty: ignore[unresolved-import]
import e00667_tables as t667  # ty: ignore[unresolved-import]
import e00786_redirect as red  # ty: ignore[unresolved-import]
import polars as pl

CAMS_COLUMNS = ("cams_prev_day_mean", "cams_prev_day_csi")


def cams() -> None:
    files = [
        *sorted(t667.CAMS.glob("cams_demand_points*.parquet")),
        red.WORK / "cams_demand_points_2026-11-01_2026-12-02.parquet",
    ]
    table = (
        pl.concat([pl.read_parquet(p) for p in files]).unique(["site", "time"]).sort("site", "time")
    )
    table.write_parquet(red.WORK / "cams_demand_points_extended.parquet")
    print(table.group_by("site").agg(pl.col("time").max()).sort("site").head(3), table.height)


def trailing() -> None:
    t667.OUT = red.INPUTS / "trailing437"  # ty: ignore[invalid-assignment]
    t667.CAMS_EXTENDED = red.WORK / "cams_demand_points_extended.parquet"  # ty: ignore[invalid-assignment]
    t667.setup()
    f437.common.GRID_END = datetime(2026, 12, 31, 23, 30, tzinfo=UTC)
    t667.OUT.mkdir(parents=True, exist_ok=True)
    local_date = f437.local_date_codes()
    daily = {"school": f437.school_columns(), "national": f437.national_daily()}
    for row in f437.prep.primaries().iter_rows(named=True):
        target = f437.table_path(site=row["site"])
        if target.exists():
            continue
        table = f437.site_table(row=row, local_date=local_date, daily=daily)
        bad = {
            c: int(table[c].null_count() + table[c].is_nan().sum())
            for c in f437.BUNDLES["T"] + f437.BUNDLES["S"]
            if c not in CAMS_COLUMNS
        }
        assert not any(bad.values()), (row["site"], bad)
        # CAMS publishes the previous day after a delay, so the origins after 2026-12-03 have no
        # previous-day CAMS value here. Arm B sets both columns to 0.0, so they are not read.
        tmp = target.with_suffix(".tmp")
        table.write_parquet(tmp)
        tmp.rename(target)
        print(row["site"], table.height, "rows, last origin", table["origin_us"].max(), flush=True)


def drop() -> None:
    import e00704_tables as t704  # ty: ignore[unresolved-import]

    t704.SOURCE = red.INPUTS / "trailing437"  # ty: ignore[invalid-assignment]
    t704.ROOT = red.ROOT  # ty: ignore[invalid-assignment]
    t667.CAMS_EXTENDED = red.WORK / "cams_demand_points_extended.parquet"  # ty: ignore[invalid-assignment]
    t667.setup()
    f437.common.GRID_END = datetime(2026, 12, 31, 23, 30, tzinfo=UTC)
    f437.TRAILING_DIR = t704.arm_dir(arm="drop")  # never experiment 667's folder
    t704.build(arm="drop", sites=[])


if __name__ == "__main__":
    {"cams": cams, "trailing": trailing, "drop": drop}[sys.argv[1]]()
