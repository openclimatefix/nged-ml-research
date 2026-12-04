"""Experiment 750's reproduction gate: refitted seeds 0 and 1 against experiment 740's stored arm R.

For each month and seed, the refitted forecast at NGED's 13 delivery levels (`seed_preds13` under
experiment 750's root) is joined to experiment 740's stored forecast on the series, the origin, and
the valid time. The gate passes when both frames hold the same rows and the largest absolute
quantile difference, as a share of capacity, is at most `GATE_TOLERANCE` in every month and seed.
The result is written to `checks/reproduction_gate.json` under the root; a failed gate exits with
code 4, which differs from a failed phase (3) and a missing marker (5).

Usage: python e00750_gate.py [--seeds 0 1] [--months ...] [--report-only]
`--report-only` (the smoke run, whose one-epoch networks cannot match) prints and writes the
differences without failing.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Final

import e00750_common as mine
import polars as pl

KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
GATE_FAILED_EXIT: Final[int] = 4


def root() -> Path:
    """Return experiment 750's root: `E750_ROOT`, or the data folder."""
    override = os.environ.get("E750_ROOT")
    return Path(override).resolve() if override else mine.DATA_DIR


def largest_difference(*, month: str, seed: int) -> dict[str, float | int]:
    """Return the row counts and the largest absolute 13-level difference for one month and seed.

    Args:
        month: The fold, such as `2026-03`.
        seed: The seed.

    Returns:
        The refitted and stored row counts, the joined row count, and the largest absolute quantile
        difference as a share of capacity (infinite when the rows differ).
    """
    name = f"{month}_s{seed}.parquet"
    refit_path = root() / "arm_R" / "work" / "gsp" / "seed_preds13" / mine.TAG / name
    refit = pl.read_parquet(refit_path).with_columns(pl.col("time_series_id").cast(pl.Int32))
    stored = pl.read_parquet(mine.E740_SEED_PREDS13 / name).with_columns(
        pl.col("time_series_id").cast(pl.Int32)
    )
    joined = refit.join(stored, on=KEYS, how="inner", suffix="_stored", validate="1:1")
    rows_match = joined.height == refit.height == stored.height
    diffs = joined.select(
        pl.max_horizontal(
            *[(pl.col(q) - pl.col(f"{q}_stored")).abs().max() for q in mine.DELIVERY_COLUMNS]
        )
    ).item()
    return {
        "refit_rows": refit.height,
        "stored_rows": stored.height,
        "joined_rows": joined.height,
        "largest_difference": float(diffs) if rows_match else float("inf"),
    }


def main() -> None:
    """Compare every month and seed, write the record, and exit 4 if the gate fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(mine.GATE_SEEDS))
    parser.add_argument("--months", nargs="+", default=list(mine.MONTHS))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    record = {
        f"{month}_s{seed}": largest_difference(month=month, seed=seed)
        for month in args.months
        for seed in args.seeds
    }
    worst = max(r["largest_difference"] for r in record.values())
    passed = worst <= mine.GATE_TOLERANCE
    body = {"tolerance": mine.GATE_TOLERANCE, "worst": worst, "passed": passed, "cells": record}
    target = root() / "checks" / "reproduction_gate.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(body, indent=1))
    for cell, r in record.items():
        print(f"{cell}: rows {r['refit_rows']:,} / {r['stored_rows']:,}, "
              f"largest difference {r['largest_difference']:.3g}")  # fmt: skip
    print(f"reproduction gate: worst {worst:.3g} against {mine.GATE_TOLERANCE:g}: "
          f"{'PASSED' if passed else 'FAILED'}; wrote {target}", flush=True)  # fmt: skip
    if not passed and not args.report_only:
        sys.exit(GATE_FAILED_EXIT)


if __name__ == "__main__":
    main()
