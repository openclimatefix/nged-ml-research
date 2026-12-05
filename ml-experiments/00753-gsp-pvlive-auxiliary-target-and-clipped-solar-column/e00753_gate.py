"""Experiment 753's known-answer gates: arms X0 and S0 against experiment 750's stored arm R.

Arm X0 is arm X with an auxiliary weight of zero, and arm S0 is arm S with both solar inputs forced
to exact zero and the new weights starting at zero. Each must reproduce experiment 750's stored
forecasts of arm R (seed 0, the gate months), so a refit through this experiment's code path is
arm R's refit. For each month, the refitted forecast at NGED's 13 delivery levels (`seed_preds13`
under the arm's root) is joined to experiment 750's stored forecast on the series, the origin, and
the valid time. The gate passes when both frames hold the same rows, no quantile is NaN or null,
and the largest absolute quantile difference, as a share of capacity, is at most `GATE_TOLERANCE`;
a pass with a difference above `GATE_LOOSE` is a loose reproduction (experiment 750's own
reproduction had one cell at 2.25e-4, from nondeterministic GPU arithmetic). The result is written
to `<arm root>/checks/known_answer_gate.json`; a failed gate exits with code 4, which differs from
a failed phase (3) and a missing marker (5).

Usage: python e00753_gate.py --arm {X0,S0} [--seeds 0] [--months 2025-12 2026-06]
    [--reference-arm R] [--report-only]
`--reference-arm R` compares with a smoke run of experiment 740's arm R under `<root>/R` instead of
experiment 750's stored files, and `--report-only` (the smoke run) prints and writes the
differences without failing on their size, but still fails when the rows differ or a quantile is
NaN or null.
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Final

import e00753_common as mine
import polars as pl

KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
GATE_TOLERANCE: Final[float] = 1e-3
"""The largest allowed absolute quantile difference, as a share of capacity, over all 13 levels."""
GATE_LOOSE: Final[float] = 1e-4
"""A pass with a larger difference than this is reported as a loose reproduction."""


def reference_dir(*, reference_arm: str | None) -> Path:
    """Return the folder of the forecasts the gate compares with."""
    if reference_arm is None:
        return mine.E750_SEED_PREDS13
    return mine.seed_dir(arm=reference_arm)


def largest_difference(
    *, arm: str, month: str, seed: int, reference: Path
) -> dict[str, float | int]:
    """Return the row counts and the largest absolute 13-level difference for one month and seed.

    Args:
        arm: The gate arm, X0 or S0.
        month: The fold, such as `2025-12`.
        seed: The seed.
        reference: The folder of the reference forecasts.

    Returns:
        The refitted and stored row counts, the joined row count, and the largest absolute quantile
        difference as a share of capacity (infinite when the rows differ).
    """
    name = f"{month}_s{seed}.parquet"
    refit = pl.read_parquet(mine.seed_dir(arm=arm) / name).with_columns(
        pl.col("time_series_id").cast(pl.Int32)
    )
    stored = pl.read_parquet(reference / name).with_columns(pl.col("time_series_id").cast(pl.Int32))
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
    """Return the torch, CUDA, and GPU driver versions, for comparison with experiment 750's run."""
    import torch  # ty: ignore[unresolved-import]

    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return {"torch": torch.__version__, "cuda": str(torch.version.cuda), "driver": driver}


def main() -> None:
    """Compare every month and seed, write the record, and exit 4 if the gate fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("X0", "S0"), required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[mine.GATE_SEED])
    parser.add_argument("--months", nargs="+", default=list(mine.GATE_MONTHS))
    parser.add_argument("--reference-arm", default=None)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    reference = reference_dir(reference_arm=args.reference_arm)
    record = {
        f"{month}_s{seed}": largest_difference(
            arm=args.arm, month=month, seed=seed, reference=reference
        )
        for month in args.months
        for seed in args.seeds
    }
    worst = max(float(r["largest_difference"]) for r in record.values())
    rows_match = all(r["rows_match"] for r in record.values())
    passed = worst <= GATE_TOLERANCE
    body = {
        "arm": args.arm,
        "reference": str(reference),
        "tolerance": GATE_TOLERANCE,
        "loose_above": GATE_LOOSE,
        "worst": worst if math.isfinite(worst) else "inf",
        "passed": passed,
        "loose": passed and worst > GATE_LOOSE,
        "rows_match": rows_match,
        "versions": versions(),
        "cells": {
            cell: {
                k: (v if not isinstance(v, float) or math.isfinite(v) else "inf")
                for k, v in r.items()
            }
            for cell, r in record.items()
        },
    }
    target = mine.arm_dir(arm=args.arm) / "checks" / "known_answer_gate.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(body, indent=1))
    for cell, r in record.items():
        print(
            f"{args.arm} {cell}: rows {r['refit_rows']:,} / {r['stored_rows']:,}, "
            f"largest difference {r['largest_difference']:.3g}"
        )
    print(
        f"known-answer gate {args.arm}: worst {worst:.3g} against {GATE_TOLERANCE:g}: "
        f"{'FAILED' if not passed else 'PASSED (loose)' if body['loose'] else 'PASSED'}; "
        f"wrote {target}",
        flush=True,
    )
    # A smoke run's one-epoch networks need not match to 1e-3, but its rows must, and no quantile
    # may be NaN.
    non_finite = any(r["non_finite_values"] for r in record.values())
    if not rows_match or non_finite or (not passed and not args.report_only):
        sys.exit(mine.GATE_FAILED_EXIT)


if __name__ == "__main__":
    main()
