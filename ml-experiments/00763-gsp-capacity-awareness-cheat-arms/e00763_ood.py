"""Experiment 763: how far the test capacity lies outside the training range (CPU, reads PV_Live).

For every fold of phase B and each of series 28 and 27, the script compares the capacity at each
daily 09:00 UTC origin of the test month with the capacity that the fold's networks saw in
training, which is the capacity at the daily origins of the fold's stage 2 window (the origins
before the fold's cut-off). It prints one row per fold and series and writes the same table to
`<763 data>/phase_b/scores/ood.parquet`.

Columns of the table:

- `cap_test_min` and `cap_test_max`: the smallest and largest capacity (MW) at a test origin.
- `train_max`, `train_mean`, `train_std`: the training origins' maximum, mean, and standard
  deviation (MW). The mean and standard deviation are the fold's standardiser of arm Ca.
- `share_above_max`: the share of test origins whose capacity exceeds `train_max`.
- `excess_mw` and `excess_share_of_level`: the largest test capacity minus `train_max`, in MW and
  as a share of `train_max`.
- `z_max`: the largest standardised capacity `(capacity - mean) / std` that arm Ca receives.

The script only reads PV_Live's file through `e00763_capacity.CapacityLookup`. No arm clips the
capacity or takes its ratio to the training maximum; arm Cb takes the ratio to the cut-off value.
The sealed folds are listed for completeness, and a share of 0 there is not evidence of
anything, because PV_Live ends on 2026-10-14 and the capacity of the last sealed origins is a held
value.

Usage: python e00763_ood.py
"""

import calendar
from typing import Final

import e00763_capacity as cap
import e00763_common as common
import numpy as np
import polars as pl

ORIGIN_OFFSET_US: Final[int] = 9 * 3_600_000_000
"""The origin of a day, 09:00 UTC, as microseconds after the start of the day."""


def ood_table() -> pl.DataFrame:
    """Return the table of the test capacity against the training range, per fold and series.

    Returns:
        One row per fold of `common.MONTHS_B` and series, with the columns of the module docstring
        and `window` (`development` or `sealed`).
    """
    lookup = cap.CapacityLookup(tables=cap.load_pvlive())
    rows = []
    for month in common.MONTHS_B:
        year, number = map(int, month.split("-"))
        first = cap.cutoff_us_of(month=month)
        days = calendar.monthrange(year, number)[1]
        test_origins = first + np.arange(days, dtype=np.int64) * cap.DAY_US + ORIGIN_OFFSET_US
        train_origins = cap.window_origins_us(month=month)
        for series in common.PRIMARY_SERIES:
            test = lookup.at_us(series=series, at_us=test_origins)[0]
            train = lookup.at_us(series=series, at_us=train_origins)[0]
            mean, std = float(train.mean()), float(train.std())
            rows.append(
                {
                    "month": month,
                    "window": "development" if month in common.DEVELOPMENT_MONTHS_B else "sealed",
                    "series": series,
                    "cap_test_min": float(test.min()),
                    "cap_test_max": float(test.max()),
                    "train_max": float(train.max()),
                    "train_mean": mean,
                    "train_std": std,
                    "share_above_max": float(np.mean(test > train.max() + 1e-9)),
                    "excess_mw": float(max(test.max() - train.max(), 0.0)),
                    "excess_share_of_level": float(max(test.max() - train.max(), 0.0))
                    / float(train.max()),
                    "z_max": (float(test.max()) - mean) / std,
                }
            )
    return pl.DataFrame(rows)


def main() -> None:
    """Print the table and write it beside the scores."""
    table = ood_table()
    with pl.Config(tbl_rows=60, tbl_cols=20, fmt_float="full"):
        print(table)
    target = common.DATA_DIR / common.PHASE_B_DIRNAME / "scores" / "ood.parquet"
    table.write_parquet(target)
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
