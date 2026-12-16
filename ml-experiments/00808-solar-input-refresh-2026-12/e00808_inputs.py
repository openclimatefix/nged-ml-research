"""Experiment 808: extend the analysis-weather tables of experiments 791 and 795 to 2026-11-30.

The script reuses the unedited builders of experiments 791 (`e00791_inputs.half_hours`) and 795
(`e00795_inputs.rebuild`), after pointing their module-level paths at experiment 808's folder and
moving `LAST_VALID` to 2026-11-30 23:00. It never writes to the folders of experiments 791 or 795.

For each farm it:

1. builds the whole extended 791-style table and checks that the rows up to 2026-10-31 23:00 equal
   the stored rows (largest absolute difference per column is printed and must be under 1e-9);
2. writes `analysis_half_hours_791/<farm>.parquet` as the stored rows followed by the new rows, so
   no stored row is rewritten;
3. rebuilds the 795-style table (15-minute CAMS irradiance) on that file, checks the old rows
   against the stored 795 table the same way, and writes `analysis_half_hours_795/<farm>.parquet`.

The ERA5 extras of the extension come from `e00808_fetch_era5.py`; the stored extras win on the
overlap 2026-11-01 to 2026-11-15, and the largest difference is printed.

    PYTHONPATH=<experiments 666, 791, 795 folders> .venv/bin/python e00808_inputs.py
"""

import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as p666
import e00666_solar_inputs as old  # noqa: F401
import e00791_common as p791
import e00791_inputs as b791
import e00795_common as p795
import e00795_inputs as b795
import polars as pl
from e00808_common import as_float
from studies.pv_dataset import pv_sites
from studies.sources import ML_EXPERIMENTS_DATA_DIR

NEW_LAST_VALID: Final[datetime] = datetime(2026, 11, 30, 23, 0, tzinfo=UTC)
OLD_LAST_VALID: Final[datetime] = datetime(2026, 10, 31, 23, 0, tzinfo=UTC)
OUT: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00808-solar-input-refresh-2026-12" / "inputs"
ERA5_NEW_DIR: Final[Path] = OUT / "era5_extra"
ERA5_MERGED_DIR: Final[Path] = OUT / "era5_extra_merged"
OUT_791: Final[Path] = OUT / "analysis_half_hours_791"
OUT_795: Final[Path] = OUT / "analysis_half_hours_795"
TOLERANCE: Final[float] = 1e-9
EXPECTED_NEW_ROWS: Final[int] = 30 * 48
"""Every half-hour stamp of 2026-11-01 00:30 to 2026-11-30 23:00 is one row, night included."""


def merge_era5_extras() -> None:
    """Write 791's stored extras plus the new rows after 2026-11-15 to `ERA5_MERGED_DIR`."""
    ERA5_MERGED_DIR.mkdir(parents=True, exist_ok=True)
    for stored in sorted(p791.ERA5_EXTRA_DIR.glob("*.parquet")):
        target = ERA5_MERGED_DIR / stored.name
        if stored.name != "era5_extra_2026.parquet":
            if not target.exists():
                target.write_bytes(stored.read_bytes())
            continue
        old_rows = pl.read_parquet(stored)
        new = pl.read_parquet(ERA5_NEW_DIR / "era5_extra_2026.parquet")
        keys = ["time", "latitude", "longitude"]
        joined = old_rows.join(new, on=keys, suffix="_new")
        worst = max(
            as_float((joined[c] - joined[f"{c}_new"]).abs().max())
            for c in ("dew_point_c", "pressure_hpa", "precipitation_mm", "wind_speed_ms")
        )
        print(
            f"ERA5 extras overlap rows {joined.height}, largest difference {worst:.3g}", flush=True
        )
        last = old_rows["time"].max()
        merged = pl.concat([old_rows, new.filter(pl.col("time") > last)]).sort(keys)
        merged.write_parquet(target)
        print(f"ERA5 extras: {old_rows.height} stored + {merged.height - old_rows.height} new rows")


def compare_old_rows(*, new: pl.DataFrame, stored: pl.DataFrame, label: str) -> None:
    """Raise unless the rows of `new` at the stored stamps equal the stored rows."""
    joined = stored.join(new, on="time", suffix="_new", validate="1:1")
    if joined.height != stored.height:
        msg = f"{label}: {stored.height - joined.height} stored rows are missing from the rebuild"
        raise ValueError(msg)
    worst = 0.0
    for column in stored.columns:
        if column == "time" or not stored[column].dtype.is_float():
            continue
        diff = (joined[column] - joined[f"{column}_new"]).abs().max()
        worst = max(worst, 0.0 if diff is None else as_float(diff))
    print(f"{label}: stored-row rebuild largest absolute difference {worst:.3g}", flush=True)
    if worst > TOLERANCE:
        msg = f"{label}: rebuilt rows differ from the stored rows by {worst}"
        raise ValueError(msg)


def main() -> None:
    """Write the extended 791-style and 795-style tables for every farm."""
    merge_era5_extras()
    p791.ERA5_EXTRA_DIR = ERA5_MERGED_DIR  # ty: ignore[invalid-assignment]
    p666.SOLAR_GRID_END = datetime(2026, 12, 2, tzinfo=UTC)  # ty: ignore[invalid-assignment]
    # experiment 666's sun grid stops at 2026-11-17 and its callers filter silently, so it moves too
    p791.LAST_VALID = NEW_LAST_VALID  # ty: ignore[invalid-assignment]
    p795.ANALYSIS_791_DIR = OUT_791  # ty: ignore[invalid-assignment]
    stored_791 = p795.DIR_791 / "inputs" / "analysis_half_hours"
    stored_795 = p795.REAL_DIR / "inputs" / "analysis_half_hours"
    OUT_791.mkdir(parents=True, exist_ok=True)
    OUT_795.mkdir(parents=True, exist_ok=True)
    for row in pv_sites().iter_rows(named=True):
        site = row["site"]
        hourly = b791.hourly_table(site=site, latitude=row["latitude"], longitude=row["longitude"])
        full = b791.half_hours(hourly=hourly, latitude=row["latitude"], longitude=row["longitude"])
        old_791 = pl.read_parquet(stored_791 / f"{site}.parquet")
        compare_old_rows(new=full, stored=old_791, label=f"farm {site} table 791")
        new_rows = full.filter(pl.col("time") > OLD_LAST_VALID).select(old_791.columns)
        if new_rows.height != EXPECTED_NEW_ROWS:
            msg = f"farm {site}: {new_rows.height} new rows, expected {EXPECTED_NEW_ROWS}"
            raise ValueError(msg)
        extended = pl.concat([old_791, new_rows.cast(old_791.schema)]).sort("time")
        extended.write_parquet(OUT_791 / f"{site}.parquet")
        rebuilt, change = b795.rebuild(site=site)
        old_795 = pl.read_parquet(stored_795 / f"{site}.parquet")
        compare_old_rows(new=rebuilt, stored=old_795, label=f"farm {site} table 795")
        new_795 = rebuilt.filter(pl.col("time") > OLD_LAST_VALID).select(old_795.columns)
        ext_795 = pl.concat([old_795, new_795.cast(old_795.schema)]).sort("time")
        ext_795.write_parquet(OUT_795 / f"{site}.parquet")
        print(
            f"farm {site}: 791 {old_791.height}->{extended.height} rows, "
            f"795 {old_795.height}->{ext_795.height} rows, mean ghi change {change:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
    sys.exit(0)
