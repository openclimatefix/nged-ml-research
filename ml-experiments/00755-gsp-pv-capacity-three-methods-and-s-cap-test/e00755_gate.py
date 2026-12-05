# ruff: noqa: E501
"""Experiment 755's known-answer gate: arm S1 against experiment 753's stored arm S.

Arm S1 is the S-cap code with the capacity ratio held at 1 on every row, started from experiment
753's pre-trained arm S states. It must reproduce experiment 753's stored arm S (seed 0, the gate
months 2025-12 and 2026-06), so a refit through this experiment's code path is arm S's refit. For
each month, the refitted forecast at NGED's 13 delivery levels is joined to experiment 753's
stored forecast on the series, the origin, and the valid time. The gate passes when both frames
hold the same rows, no quantile is NaN or null, and the largest absolute quantile difference, as a
share of capacity, is at most `GATE_TOLERANCE` (1e-3). A pass with a difference above `GATE_LOOSE`
(1e-4) is a loose reproduction. The result is written to
`<755 root>/S1/checks/known_answer_gate.json`, and a failed gate exits with code 4, which differs
from a failed phase (3), a missing marker (5), and the launcher's busy-GPU code (75).

The gate needs the smoke-review marker (the code-review marker in a smoke run) and never reads experiment 753's review markers.
Run with `PYTHONPATH` holding every experiment folder (`source ml-experiments/00524*/env.sh`).

Usage: python e00755_gate.py [--seeds 0] [--months 2025-12 2026-06] [--report-only]
`--report-only` (the smoke run) prints and writes the differences without failing on their size,
but still fails when the rows differ or a quantile is NaN or null.
"""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Final

import e00755_common as common
import e00755_scap_common as mine
import polars as pl

KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
GATE_ARM: Final[str] = "S1"


def largest_difference(
    *, arm: str, month: str, seed: int, reference: Path
) -> dict[str, float | int | bool]:
    """Return the row counts and the largest absolute 13-level difference for one month and seed.

    Args:
        arm: The gate arm (`S1`).
        month: The fold, such as `2025-12`.
        seed: The seed.
        reference: The folder of experiment 753's stored arm S forecasts.

    Returns:
        The refitted and stored row counts, the joined row count, whether the rows match, the
        count of non-finite values, and the largest absolute quantile difference as a share of
        capacity (infinite when the rows differ).
    """
    name = f"{month}_s{seed}.parquet"
    refit = pl.read_parquet(mine.seed_dir(arm=arm) / name).with_columns(
        pl.col("time_series_id").cast(pl.Int32)
    )
    stored = pl.read_parquet(reference / name).with_columns(pl.col("time_series_id").cast(pl.Int32))
    joined = refit.join(stored, on=KEYS, how="inner", suffix="_stored", validate="1:1")
    rows_match = joined.height == refit.height == stored.height
    names = [*mine.DELIVERY_COLUMNS, *[f"{q}_stored" for q in mine.DELIVERY_COLUMNS]]
    # Polars' `max` skips NaN, so a non-finite quantile on either side fails the cell outright.
    non_finite = joined.select(
        pl.sum_horizontal(*[(~pl.col(c).is_finite()).fill_null(True).sum() for c in names])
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
    """Return the torch, CUDA, and GPU driver versions, for comparison with experiment 753's run."""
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
    parser.add_argument("--seeds", nargs="+", type=int, default=[mine.GATE_SEED])
    parser.add_argument("--months", nargs="+", default=list(mine.GATE_MONTHS))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    try:
        marker = "code_review" if mine.is_smoke() else "smoke_review"
        mine.require_marker(marker=marker, script=Path(sys.argv[0]).name)
    except mine.GateError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        sys.exit(mine.MISSING_MARKER_EXIT)
    reference = mine.CONTROL_SEED_PREDS13
    record = {
        f"{month}_s{seed}": largest_difference(
            arm=GATE_ARM, month=month, seed=seed, reference=reference
        )
        for month in args.months
        for seed in args.seeds
    }
    worst = max(float(r["largest_difference"]) for r in record.values())
    rows_match = all(r["rows_match"] for r in record.values())
    passed = worst <= mine.GATE_TOLERANCE
    body = {
        "arm": GATE_ARM,
        "reference": str(reference),
        "tolerance": mine.GATE_TOLERANCE,
        "loose_above": mine.GATE_LOOSE,
        "worst": worst if math.isfinite(worst) else "inf",
        "passed": passed,
        "loose": passed and worst > mine.GATE_LOOSE,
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
    target = mine.arm_dir(arm=GATE_ARM) / "checks" / "known_answer_gate.json"
    common.write_text_atomic(target=target, text=json.dumps(body, indent=1))
    for cell, r in record.items():
        print(
            f"{GATE_ARM} {cell}: rows {r['refit_rows']:,} / {r['stored_rows']:,}, "
            f"largest difference {r['largest_difference']:.3g}"
        )
    print(
        f"known-answer gate {GATE_ARM}: worst {worst:.3g} against {mine.GATE_TOLERANCE:g}: "
        f"{'FAILED' if not passed else 'PASSED (loose)' if body['loose'] else 'PASSED'}; "
        f"wrote {target}",
        flush=True,
    )
    non_finite = any(r["non_finite_values"] for r in record.values())
    if not rows_match or non_finite or (not passed and not args.report_only):
        sys.exit(mine.GATE_FAILED_EXIT)


if __name__ == "__main__":
    main()
