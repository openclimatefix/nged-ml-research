"""Experiment 771: the thermal-lag and solar-gain tables of every site (CPU, weather only).

Writes `inputs/trailing437_nodes/{site}.parquet` with experiment 437's own `site_table`, as
experiment 633's `build` does for the 4 nodes, from the ensemble summaries only. The two
previous-day CAMS columns (`cams_prev_day_mean`, `cams_prev_day_csi`) are NaN for a public GSP,
which has no CAMS file; every arm of experiment 771 sets both columns to zero in training and
scoring, so those two columns are exempt from the finite check, and every other column of bundles
T and S must be finite. Series 27 and 28 read experiment 760's hourly CAMS file for the same
columns, which the zeroing then overrides.

Usage: python e00771_trailing.py [--sites G01 ...]
"""

import argparse
from typing import Final

import e00418_prep as prep418  # ty: ignore[unresolved-import]
import e00437_features as f437  # ty: ignore[unresolved-import]
import e00622_b1 as b1  # ty: ignore[unresolved-import]
import e00633_common as k633  # ty: ignore[unresolved-import]
import e00771_common as k
import e00771_rows as rows
import e00771_sites as sites
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

OUT: Final = k.INPUTS / "trailing437_nodes"
CAMS_HOURLY: Final = (
    ML_EXPERIMENTS_DATA_DIR
    / "00760-gsp-extended-folds-arm-r-family"
    / "inputs"
    / "cams_hourly_d1_d6.parquet"
)
CAMS_COLUMNS: Final[tuple[str, ...]] = ("cams_prev_day_mean", "cams_prev_day_csi")


def setup(*, subset: str) -> pl.DataFrame:
    """Install the site table, the grid, and the builder's globals; return the site table."""
    k633.GRID_END = rows.GRID_END  # ty: ignore[invalid-assignment]
    k633.redirect()
    table = sites.install(subset=subset)
    b1.SITES = tuple(table["site"].to_list())
    b1.install_for_build()
    f437.common.GRID_END = rows.GRID_END
    prep418.CAMS_PATH = CAMS_HOURLY
    f437.TRAILING_DIR = OUT
    return table


def main() -> None:
    """Write each site's table atomically, skipping those that exist."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="all")
    parser.add_argument("--sites", nargs="*", default=None)
    args = parser.parse_args()
    setup(subset=args.subset)
    OUT.mkdir(parents=True, exist_ok=True)
    local_date = f437.local_date_codes()
    daily = {"school": f437.school_columns(), "national": f437.national_daily()}
    for row in f437.prep.primaries().iter_rows(named=True):
        if args.sites and row["site"] not in args.sites:
            continue
        target = f437.table_path(site=row["site"])
        if k.stamp_matches(path=target, group="inputs"):
            print(f"{row['site']}: exists", flush=True)
            continue
        f437.prep.SUMMARY_DIR = (
            rows.NGED_SUMMARIES if row["site"] in sites.NGED_SITES else k.SUMMARIES
        )
        table = f437.site_table(row=row, local_date=local_date, daily=daily)
        checked = [c for c in f437.BUNDLES["T"] + f437.BUNDLES["S"] if c not in CAMS_COLUMNS]
        bad = {c: int(table[c].null_count() + table[c].is_nan().sum()) for c in checked}
        if any(bad.values()):
            msg = f"{row['site']}: bundle T or S not finite {bad}"
            raise ValueError(msg)
        partial = target.with_name(target.name + ".partial")
        table.write_parquet(partial)
        partial.replace(target)
        k.write_stamp(path=target, group="inputs")
        print(row["site"], table.height, "rows", flush=True)


if __name__ == "__main__":
    main()
