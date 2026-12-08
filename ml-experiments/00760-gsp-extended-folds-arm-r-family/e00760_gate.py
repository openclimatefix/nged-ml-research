"""Experiment 760's reproduction gate: arm R's refitted seeds against experiment 750's stored arm R.

For each fold of `GATE_FOLDS` (2026-05 to 2026-10) and seed 0 to 9, the 13-level forecast of arm R
here (`seed_preds13` under the root) is joined to experiment 750's on the series, the origin, and
the valid time. The gate passes when both hold the same rows, no quantile is NaN or null, and the
largest absolute quantile difference, as a share of capacity, is at most `REPRO_TOL` in every fold
and seed. A failed gate exits with code 4.

Two readings never fail the gate. Fold 2026-04 against experiment 750 (`--audit`) goes to
`checks/fold_2026_04_against_750.json`: the long cache gives that fold's early-stopping rows
runs that experiment 750's cache lacked. Arm RL against experiment 751's stored R3L forecasts on
`GATE_FOLDS` (`--rl`) goes to `checks/rl_against_751.json`.

Usage: python e00760_gate.py [--seeds 0 ... 9] [--months ...] [--report-only] [--audit | --rl]
`--report-only` (the smoke run, whose one-epoch networks cannot match) prints and writes the
differences without failing on their size, but still fails when the rows differ or a quantile is
NaN or null.
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00760_common as mine
import polars as pl

KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
LOOSE: Final[float] = 1e-4
"""A pass with a difference above this is reported as a loose reproduction."""


def forecast_path(*, root: Path, month: str, seed: int) -> Path:
    """Return the path of a 13-level forecast under an arm's root."""
    return root / "work" / k740.GROUP / "seed_preds13" / k740.TAG / f"{month}_s{seed}.parquet"


def largest_difference(*, refit: Path, stored: Path) -> dict[str, float | int | bool]:
    """Return the row counts and the largest absolute 13-level difference of two forecast files.

    Args:
        refit: The forecast of this experiment.
        stored: The stored forecast it is compared with.

    Returns:
        The row counts, the joined row count, the count of non-finite quantiles, and the largest
        absolute quantile difference as a share of capacity (infinite when the rows differ).
    """
    first = pl.read_parquet(refit).with_columns(pl.col("time_series_id").cast(pl.Int32))
    second = pl.read_parquet(stored).with_columns(pl.col("time_series_id").cast(pl.Int32))
    joined = first.join(second, on=KEYS, how="inner", suffix="_stored", validate="1:1")
    rows_match = joined.height == first.height == second.height
    columns = [*k740.DELIVERY_COLUMNS, *[f"{q}_stored" for q in k740.DELIVERY_COLUMNS]]
    # Polars' `max` skips NaN, so a non-finite quantile on either side fails the cell outright.
    non_finite = joined.select(
        pl.sum_horizontal(*[(~pl.col(c).is_finite()).fill_null(True).sum() for c in columns])
    ).item()
    diffs = joined.select(
        pl.max_horizontal(
            *[(pl.col(q) - pl.col(f"{q}_stored")).abs().max() for q in k740.DELIVERY_COLUMNS]
        )
    ).item()
    ok = rows_match and not non_finite and diffs is not None
    return {
        "refit_rows": first.height, "stored_rows": second.height, "joined_rows": joined.height,
        "rows_match": rows_match, "non_finite_values": int(non_finite or 0),
        "largest_difference": float(diffs) if ok else float("inf"),
    }  # fmt: skip


def versions() -> dict[str, str]:
    """Return the torch, CUDA, and GPU driver versions, for comparison with earlier runs."""
    import torch  # ty: ignore[unresolved-import]

    driver = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    ).stdout.strip()  # fmt: skip
    return {"torch": torch.__version__, "cuda": str(torch.version.cuda), "driver": driver}


def finite_or_text(*, value: object) -> object:
    """Return `value`, or the text `inf` for a float that is not finite (JSON cannot hold one)."""
    return "inf" if isinstance(value, float) and not math.isfinite(value) else value


def summarise(*, record: dict[str, dict[str, Any]], tolerance: float) -> dict[str, Any]:
    """Return the gate's verdict on a record of cells (each cell a `largest_difference` result)."""
    worst = max(float(r["largest_difference"]) for r in record.values())
    passed = worst <= tolerance
    return {
        "tolerance": tolerance, "loose_above": LOOSE,
        "worst": worst if math.isfinite(worst) else "inf", "passed": passed,
        "loose": passed and worst > LOOSE,
        "rows_match": all(r["rows_match"] for r in record.values()),
        "non_finite": any(r["non_finite_values"] for r in record.values()),
        "cells": {
            c: {k: finite_or_text(value=v) for k, v in r.items()} for c, r in record.items()
        },
    }  # fmt: skip


def main() -> None:
    """Compare every fold and seed, write the record, and exit 4 if the gate fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(mine.SEEDS))
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--report-only", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--audit", action="store_true")
    group.add_argument("--rl", action="store_true")
    args = parser.parse_args()
    if args.audit:
        months, name, report_only = [mine.AUDIT_FOLD], "fold_2026_04_against_750", True
    elif args.rl:
        months, name, report_only = list(mine.GATE_FOLDS), "rl_against_751", True
    else:
        months, name, report_only = (
            list(args.months or mine.GATE_FOLDS),
            "reproduction_gate",
            args.report_only,
        )
    root = mine.experiment_root()
    record = {}
    for month in months:
        for seed in args.seeds:
            if args.rl:
                mine_path = forecast_path(root=root / "arm_RL", month=month, seed=seed)
                stored = (
                    mine.E751_ROOT / "arm_R3L" / "work" / k740.GROUP / "seed_preds13" / k740.TAG
                    / f"{month}_s{seed}.parquet"
                )  # fmt: skip
            else:
                mine_path = forecast_path(root=root / "arm_R", month=month, seed=seed)
                stored = forecast_path(root=mine.E750_ARM_R, month=month, seed=seed)
            record[f"{month}_s{seed}"] = largest_difference(refit=mine_path, stored=stored)
    body = summarise(record=record, tolerance=mine.REPRO_TOL)
    if not args.audit and not args.rl:
        body["versions"] = versions()
    target = root / "checks" / f"{name}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(body, indent=1))
    for cell, r in record.items():
        print(
            f"{cell}: rows {r['refit_rows']:,} / {r['stored_rows']:,}, "
            f"largest difference {r['largest_difference']:.3g}"
        )
    state = "FAILED" if not body["passed"] else "PASSED (loose)" if body["loose"] else "PASSED"
    print(
        f"{name}: worst {body['worst']} against {mine.REPRO_TOL:g}: {state}; wrote {target}",
        flush=True,
    )
    # A smoke run's one-epoch networks cannot match, but its rows must, and no quantile may be NaN.
    if args.audit or args.rl:
        return
    if not body["rows_match"] or body["non_finite"] or (not body["passed"] and not report_only):
        sys.exit(mine.GATE_FAILED_EXIT)


if __name__ == "__main__":
    main()
