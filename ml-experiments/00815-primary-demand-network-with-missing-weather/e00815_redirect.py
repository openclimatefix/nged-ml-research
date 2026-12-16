"""Experiment 815 (copy of experiment 786's `e00786_redirect.py` without the refit-time blocks).

Points the input readers of experiments 667, 677, and 704 at the copies of experiment 786's inputs
and work folders under this experiment's data folder (read and written here, never under another
experiment's folder). The fold is a calendar month: its cut-off is the first of the month.
"""

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import e00667_extend as x667  # ty: ignore[import-not-found]
import e00677_extend as x677  # ty: ignore[import-not-found]
from studies.sources import ML_EXPERIMENTS_DATA_DIR

ROOT: Final[Path] = next(ML_EXPERIMENTS_DATA_DIR.glob("00815-*"))
WORK: Final[Path] = ROOT / "work"
INPUTS: Final[Path] = ROOT / "inputs"
GRID_END: Final[datetime] = datetime(2026, 12, 31, 23, 30, tzinfo=UTC)

for _x in (x667, x677):
    _x.E607 = WORK  # ty: ignore[invalid-assignment]
    _x.OUT_ROOT = ROOT  # ty: ignore[invalid-assignment]
    _x.RAW_DIR = INPUTS / "raw"  # ty: ignore[invalid-assignment]
    _x.GRID_END = GRID_END  # ty: ignore[invalid-assignment]

if os.environ.get("E00704_ARM"):
    import e00704_arm as arm  # ty: ignore[import-not-found]

    arm.TABLES = INPUTS / f"trailing437_{arm.ARM}"  # ty: ignore[invalid-assignment]
