"""Experiment 808: append the new ENS rows to experiment 792's stored tables, in a new folder.

For each farm, compares the rebuilt rows of the stored runs (2026-11-25 to 2026-11-27) with the
stored rows, then writes `ens_extended/<farm>.parquet` as the stored rows followed by the rows of
the runs of 2026-11-28 to 2026-11-30. Stored rows are not rewritten.
"""

import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import polars as pl
from e00808_common import as_float
from studies.sources import ML_EXPERIMENTS_DATA_DIR

LAST_STORED_RUN: Final[datetime] = datetime(2026, 11, 27, tzinfo=UTC)
OUT: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00808-solar-input-refresh-2026-12"
STORED: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00792-solar-network-extra-ens-weather-inputs" / "inputs"
)
EXPECTED_NEW_RUNS: Final[int] = 3
DAY_BANDS: Final[int] = 14
"""Runs of 2026-11-28 to 2026-11-30, and the day bands of experiment 666 that each run must hold."""
KEYS: Final[list[str]] = ["init_time", "time"]


def main() -> None:
    """Compare the overlap and write the extended tables."""
    (OUT / "ens_extended").mkdir(exist_ok=True)
    for site in "ABCDEF":
        stored = pl.read_parquet(STORED / f"{site}.parquet")
        new = pl.read_parquet(OUT / "ens_new" / f"{site}.parquet")
        if new.columns != stored.columns:
            msg = f"farm {site}: columns differ"
            raise ValueError(msg)
        overlap_new = new.filter(pl.col("init_time") <= LAST_STORED_RUN)
        overlap_old = stored.filter(pl.col("init_time") >= overlap_new["init_time"].min())
        joined = overlap_old.join(overlap_new, on=KEYS, suffix="_n", validate="1:1")
        worst = 0.0
        for c in stored.columns:
            if c in KEYS or not stored[c].dtype.is_float():
                continue
            d = (joined[c] - joined[f"{c}_n"]).abs().max()
            worst = max(worst, 0.0 if d is None else as_float(d))
        print(
            f"farm {site}: overlap rows {overlap_old.height} stored, {overlap_new.height} rebuilt, "
            f"{joined.height} matched, largest difference {worst:.3g}"
        )
        if joined.height != overlap_old.height or overlap_new.height != overlap_old.height:
            msg = f"farm {site}: overlap row counts differ"
            raise ValueError(msg)
        runs = (
            new.filter(pl.col("init_time") > LAST_STORED_RUN)
            .group_by("init_time")
            .agg(
                pl.col("day").n_unique().alias("bands"),
                pl.col("lead_hours").min().alias("first_lead"),
                pl.col("lead_hours").max().alias("last_lead"),
            )
        )
        if runs.height != EXPECTED_NEW_RUNS or (runs["bands"] != DAY_BANDS).any():
            msg = f"farm {site}: a new run lacks day bands or a run is missing: {runs.rows()}"
            raise ValueError(msg)
        added = new.filter(pl.col("init_time") > LAST_STORED_RUN)
        extended = pl.concat([stored, added.cast(stored.schema)])
        extended.write_parquet(OUT / "ens_extended" / f"{site}.parquet")
        print(
            f"farm {site}: {stored.height} -> {extended.height} rows; last run "
            f"{extended['init_time'].max():%Y-%m-%d}, last valid time {extended['time'].max()}"
        )


if __name__ == "__main__":
    main()
    sys.exit(0)
