"""Experiment 750's power-grid check: the rebuilt arm R grid must equal experiment 740's.

`e00740_inputs.py build` regenerates arm R's observed-power grid (experiment 607's grid with series
28 negated) under experiment 750's root. If it differs from the grid experiment 740's arm R was
trained on, the reproduction gate would fail for a reason unrelated to the fits, so the chain checks
the two files for exact equality before the first GPU phase. Exits 4 when they differ.

Usage: python e00750_grid.py
"""

import os
import sys
from pathlib import Path
from typing import Final

import e00750_common as mine
import polars as pl

GRID_DIFFERS_EXIT: Final[int] = 4


def main() -> None:
    """Compare the rebuilt grid with experiment 740's and exit 4 if they differ."""
    override = os.environ.get("E750_ROOT")
    root = Path(override).resolve() if override else mine.DATA_DIR
    rebuilt = pl.read_parquet(root / "arm_R" / "inputs" / "observed.parquet")
    stored = pl.read_parquet(mine.E740_OBSERVED)
    # `equals` ignores dtypes, so the schemas are compared too.
    same = rebuilt.schema == stored.schema and rebuilt.equals(stored, null_equal=True)
    print(f"rebuilt grid {rebuilt.shape} against experiment 740's {stored.shape}: "
          f"{'identical' if same else 'DIFFERENT'}", flush=True)  # fmt: skip
    if not same:
        sys.exit(GRID_DIFFERS_EXIT)


if __name__ == "__main__":
    main()
