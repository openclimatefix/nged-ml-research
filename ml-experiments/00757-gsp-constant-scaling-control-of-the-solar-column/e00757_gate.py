"""Experiment 757's known-answer gate: arm K1 against experiment 753's stored arm S.

Arm K1 is arm K's code with every constant fixed at 1, started from experiment 753's pre-trained
arm S states. It must reproduce experiment 753's stored arm S (seed 0, the gate months 2025-12 and
2026-06), so a refit through this experiment's code path is arm S's refit. For each month, the
refitted forecast at NGED's 13 delivery levels is joined to experiment 753's stored forecast on the
series, the origin, and the valid time. The gate passes when both frames hold the same rows, no
quantile is NaN or null, and the largest absolute quantile difference, as a share of capacity, is at
most `GATE_TOLERANCE` (1e-3). A pass with a difference above `GATE_LOOSE` (1e-4) is a loose
reproduction. The result is written to `<757 root>/K1/checks/known_answer_gate.json` with the
library versions beside those of experiment 755's own gate (read only). A failed gate exits with
code 4, which differs from a failed phase (3), a missing marker (5), and the launcher's busy-GPU
code (75).

The comparison functions are experiment 755's `e00755_gate.largest_difference` and `versions`,
which resolve their folders through `E755_ROOT`, so `e00757_common.bind_root()` runs first.

Usage: python e00757_gate.py [--seeds 0] [--months 2025-12 2026-06] [--report-only]
`--report-only` (the smoke run) prints and writes the differences without failing on their size,
but still fails when the rows differ or a quantile is NaN or null.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Final

import e00755_gate as gate755  # ty: ignore[unresolved-import]
import e00755_scap_common as s755  # ty: ignore[unresolved-import]
import e00757_common as mine

GATE_ARM: Final[str] = "K1"


def versions_of_755_gate() -> dict[str, str] | None:
    """Return the versions that experiment 755's gate recorded (read only), or None."""
    if not mine.E755_S1_GATE.exists():
        return None
    return json.loads(mine.E755_S1_GATE.read_text()).get("versions")


def main() -> None:
    """Compare every month and seed, write the record, and exit 4 if the gate fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[mine.GATE_SEED])
    parser.add_argument("--months", nargs="+", default=list(mine.GATE_MONTHS))
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    mine.bind_root(arm=GATE_ARM)
    try:
        markers = ("code_review",) if mine.is_smoke() else ("smoke_review", "second_review")
        for marker in markers:
            mine.require_marker(marker=marker, script=Path(sys.argv[0]).name)
    except mine.GateError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        sys.exit(mine.MISSING_MARKER_EXIT)
    reference = mine.S1_DIR
    record = {
        f"{month}_s{seed}": gate755.largest_difference(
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
        "versions": gate755.versions(),
        "versions_of_experiment_755_gate": versions_of_755_gate(),
        "cells": {
            cell: {
                k: (v if not isinstance(v, float) or math.isfinite(v) else "inf")
                for k, v in r.items()
            }
            for cell, r in record.items()
        },
    }
    target = s755.arm_dir(arm=GATE_ARM) / "checks" / "known_answer_gate.json"
    mine.write_text_atomic(target=target, text=json.dumps(body, indent=1))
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
