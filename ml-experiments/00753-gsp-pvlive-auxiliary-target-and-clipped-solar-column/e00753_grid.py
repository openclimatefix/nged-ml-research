# ruff: noqa: E501
"""Experiment 753's power-grid check: each arm's rebuilt arm R grid must equal experiment 740's.

`e00740_inputs.py build` regenerates arm R's observed-power grid (experiment 607's grid with series
28 negated) under each arm's root. If it differs from the grid experiment 740's arm R was trained on,
the known-answer gate would fail for a reason unrelated to the fits, so the chain checks the two
files for exact equality before the first GPU phase. Exits 4 when they differ.

Usage: python e00753_grid.py ARM
"""

import sys
from typing import Final

import e00753_common as mine
import polars as pl

GRID_DIFFERS_EXIT: Final[int] = mine.GATE_FAILED_EXIT


def main() -> None:
    """Compare the arm's rebuilt grid with experiment 740's and exit 4 if they differ."""
    arm = sys.argv[1] if len(sys.argv) > 1 else ""
    if arm not in (*mine.ARMS, "R"):
        print(f"usage: e00753_grid.py {{{'|'.join(mine.ARMS)}|R}}", file=sys.stderr)
        sys.exit(2)
    rebuilt = pl.read_parquet(mine.arm_dir(arm=arm) / "arm_R" / "inputs" / "observed.parquet")
    stored = pl.read_parquet(mine.E740_OBSERVED)
    # `equals` ignores dtypes, so the schemas are compared too.
    same = rebuilt.schema == stored.schema and rebuilt.equals(stored, null_equal=True)
    print(
        f"arm {arm}: rebuilt grid {rebuilt.shape} against experiment 740's {stored.shape}: "
        f"{'identical' if same else 'DIFFERENT'}",
        flush=True,
    )
    if not same:
        sys.exit(GRID_DIFFERS_EXIT)


if __name__ == "__main__":
    main()
