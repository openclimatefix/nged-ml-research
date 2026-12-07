"""Experiment 773: count where Elexon flags its GSP meter volumes as estimated.

Reads `half_hours.parquet` (written by `e00773_build.py`), collapses the import and export rows of
each id to one net reading per half-hour, and writes the tables and numbers that the write-up and
the figures read, under `tables/` in the experiment's data folder. Prints every number the page
quotes. Run with `DATA_PATH_INTERNAL` set, inside a memory-capped scope.
"""

import json
from datetime import UTC, datetime, timedelta
from typing import Final

import e00773_build as build
import polars as pl

OUT: Final = build.OUT_DIR
COLLAPSED: Final = OUT / "collapsed.parquet"
TABLES: Final = OUT / "tables"
WINDOW_START: Final = datetime(2021, 12, 2, tzinfo=UTC)
"""Start of the five-year window, five years before the day after the newest settlement date."""
WINDOW_END: Final = datetime(2026, 12, 2, tzinfo=UTC)
"""Exclusive end of the window; the newest settlement date in the files is 2026-12-01."""
E771_START: Final = datetime(2022, 11, 1, tzinfo=UTC)
E771_END: Final = datetime(2026, 7, 1, tzinfo=UTC)
"""Experiment 771's development window, which its admission rule and its folds read."""
E771_ADMISSION: Final = (
    build.ML_EXPERIMENTS_DATA_DIR / "00771-gsp-network-pooled-across-many-gsps" / "inputs"
) / "admission.parquet"
HALF_HOUR: Final = timedelta(minutes=30)


def collapse() -> pl.LazyFrame:
    """Return one row per id and half-hour: `mw`, `estimated`, `ii_estimated`, and `rank`.

    The build step has already chosen the latest run once per id and half-hour. The result is
    cached in `COLLAPSED`.

    Returns:
        A lazy frame over the cache, with the id as a categorical column `gsp`.
    """
    if not COLLAPSED.exists():
        pieces = []
        for year in range(2021, 2027):
            piece = (
                pl.scan_parquet(build.HALF_HOURS)
                .filter(pl.col("time").dt.year() == year)
                .select(
                    "gsp",
                    "group",
                    "time",
                    mw="latest_mw",
                    estimated="latest_estimated",
                    ii_estimated=pl.col("ii_estimated").fill_null(False),
                    ii_known=pl.col("ii_estimated").is_not_null(),
                    rank="latest_rank",
                )
                .collect()
                .with_columns(pl.col("gsp", "group").cast(pl.Categorical))
            )
            pieces.append(piece)
        pl.concat(pieces, rechunk=True).sort("gsp", "time").write_parquet(COLLAPSED)
    return pl.scan_parquet(COLLAPSED)


def in_window(*, frame: pl.LazyFrame) -> pl.LazyFrame:
    """Return the rows of `frame` inside the five-year window."""
    return frame.filter(pl.col("time") >= WINDOW_START, pl.col("time") < WINDOW_END)


def per_gsp_table(*, frame: pl.LazyFrame) -> pl.DataFrame:
    """Return the share of estimated half-hours per id: whole window, by year, first and latest run.

    Args:
        frame: The collapsed half-hours.

    Returns:
        One row per id.
    """
    window = in_window(frame=frame).with_columns(year=pl.col("time").dt.year())
    totals = window.group_by("gsp", "group").agg(
        first_date=pl.col("time").min(),
        n_half_hours=pl.len(),
        share_latest=pl.col("estimated").mean(),
        share_first=pl.col("ii_estimated").filter(pl.col("ii_known")).mean(),
        n_with_first=pl.col("ii_known").sum(),
        share_latest_where_first=pl.col("estimated").filter(pl.col("ii_known")).mean(),
        share_dfonly=pl.col("estimated").filter(pl.col("rank") == 7).mean(),
        n_df=(pl.col("rank") == 7).sum(),
    )
    by_year = (
        window.group_by("gsp", "year")
        .agg(share=pl.col("estimated").mean())
        .collect()
        .pivot(on="year", index="gsp", values="share")
        .rename({str(y): f"share_{y}" for y in range(2021, 2027)})
    )
    return (
        totals.collect().join(by_year, on="gsp", how="left").sort("share_latest", descending=True)
    )


def main() -> None:
    """Write the tables and print the numbers."""
    TABLES.mkdir(exist_ok=True)
    frame = collapse()
    table = per_gsp_table(frame=frame)
    table.cast({"gsp": pl.String, "group": pl.String}).write_csv(TABLES / "per_gsp.csv")
    print(table.head(25))
    print(json.dumps({"n_gsp": table.height}))


if __name__ == "__main__":
    main()
