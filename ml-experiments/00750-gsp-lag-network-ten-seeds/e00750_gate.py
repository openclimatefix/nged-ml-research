"""Experiment 750's reproduction gate: refitted seeds 0 and 1 against experiment 740's stored arm R.

For each month and seed, the refitted forecast at NGED's 13 delivery levels (`seed_preds13` under
experiment 750's root) is joined to experiment 740's stored forecast on the series, the origin, and
the valid time. The gate passes when both frames hold the same rows, no quantile is NaN or null,
and the largest absolute quantile difference, as a share of capacity, is at most `GATE_TOLERANCE`
in every month and seed; a pass with a difference above `GATE_LOOSE` is a loose reproduction.
The result is written to `checks/reproduction_gate.json` under the root; a failed gate exits with
code 4, which differs from a failed phase (3) and a missing marker (5).

Usage: python e00750_gate.py [--seeds 0 1] [--months ...] [--report-only]
`--report-only` (the smoke run, whose one-epoch networks cannot match) prints and writes the
differences without failing on their size, but still fails when the rows differ or a quantile
is NaN or null.
"""

import argparse
import json
import math
import os
import subprocess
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
    columns = [*mine.DELIVERY_COLUMNS, *[f"{q}_stored" for q in mine.DELIVERY_COLUMNS]]
    # Polars' `max` skips NaN, so a non-finite quantile on either side fails the cell outright.
    non_finite = joined.select(
        pl.sum_horizontal(*[(~pl.col(c).is_finite()).fill_null(True).sum() for c in columns])
    ).item()
    diffs = joined.select(
        pl.max_horizontal(
            *[(pl.col(q) - pl.col(f"{q}_stored")).abs().max() for q in mine.DELIVERY_COLUMNS]
        )
    ).item()
    ok = rows_match and not non_finite and diffs is not None
    return {
        "refit_rows": refit.height,
        "stored_rows": stored.height,
        "joined_rows": joined.height,
        "rows_match": rows_match,
        "non_finite_values": int(non_finite or 0),
        "largest_difference": float(diffs) if ok else float("inf"),
    }


def versions() -> dict[str, str]:
    """Return the torch, CUDA, and GPU driver versions, for comparison with experiment 740's run."""
    import torch

    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()  # fmt: skip
    return {"torch": torch.__version__, "cuda": str(torch.version.cuda), "driver": driver}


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
    worst = max(float(r["largest_difference"]) for r in record.values())
    rows_match = all(r["rows_match"] for r in record.values())
    passed = worst <= mine.GATE_TOLERANCE
    body = {
        "tolerance": mine.GATE_TOLERANCE,
        "loose_above": mine.GATE_LOOSE,
        "worst": worst if math.isfinite(worst) else "inf",
        "passed": passed,
        "loose": passed and worst > mine.GATE_LOOSE,
        "rows_match": rows_match,
        "versions": versions(),
        "cells": {
            cell: {k: (v if not isinstance(v, float) or math.isfinite(v) else "inf")
                   for k, v in r.items()}
            for cell, r in record.items()
        },
    }  # fmt: skip
    target = root() / "checks" / "reproduction_gate.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(body, indent=1))
    for cell, r in record.items():
        print(f"{cell}: rows {r['refit_rows']:,} / {r['stored_rows']:,}, "
              f"largest difference {r['largest_difference']:.3g}")  # fmt: skip
    print(f"reproduction gate: worst {worst:.3g} against {mine.GATE_TOLERANCE:g}: "
          f"{'FAILED' if not passed else 'PASSED (loose)' if body['loose'] else 'PASSED'}; "
          f"wrote {target}", flush=True)  # fmt: skip
    # A smoke run's one-epoch networks cannot match, but its rows must, and no quantile may be NaN.
    non_finite = any(r["non_finite_values"] for r in record.values())
    if not rows_match or non_finite or (not passed and not args.report_only):
        sys.exit(GATE_FAILED_EXIT)


if __name__ == "__main__":
    main()
