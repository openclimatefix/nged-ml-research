# ruff: noqa: ANN001, ANN201, ANN202, D103, E501
"""Experiment 786 (copy of experiment 774's script): point the input readers at new inputs.

Points the input readers of experiments 667, 677, and 704 at the inputs.

Importing this module patches module-level constants of `e00667_extend`, `e00677_extend`,
`e00667_tables`, and `e00704_arm`, so that the chain of experiment 677 (with experiment 704's arm B)
reads the ensemble summaries, ERA5 tables, observed power, raw matrices, and weather-column tables
that `e00786_build.py`, `e00786_derive_era5.py`, `e00786_fetch_cams_demand.py`, and `e00786_tables.py`
wrote under `data/ml-experiments/00786-*/`. No earlier experiment's file is written.

`E00786_REFIT_TIME` (an ISO timestamp such as 2026-12-08T00:00:00+00:00) replaces the first-of-month
cut-off of `e00677_fold`: its `FINAL_START` is the refit time, so every training row is cut at the
refit time (and 3.5 h earlier for targets, by experiment 677's rule).
"""

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import e00667_extend as x667  # ty: ignore[import-not-found]
import e00677_extend as x677  # ty: ignore[import-not-found]
from studies.sources import ML_EXPERIMENTS_DATA_DIR

ROOT: Final[Path] = next(ML_EXPERIMENTS_DATA_DIR.glob("00786-*"))
WORK: Final[Path] = ROOT / "work"
INPUTS: Final[Path] = ROOT / "inputs"
GRID_END: Final[datetime] = datetime(2026, 12, 31, 23, 30, tzinfo=UTC)
"""The last origin (2026-12-07 09:00) plus 351 hours is 2026-12-22; the grid is rounded up to the month end."""

for _x in (x667, x677):
    _x.E607 = WORK  # ty: ignore[invalid-assignment]
    _x.OUT_ROOT = ROOT  # ty: ignore[invalid-assignment]
    _x.RAW_DIR = INPUTS / "raw"  # ty: ignore[invalid-assignment]
    _x.GRID_END = GRID_END  # ty: ignore[invalid-assignment]

if os.environ.get("E00786_REFIT_TIME"):
    import e00397_prep as prep  # ty: ignore[import-not-found]
    import e00428_data as data  # ty: ignore[import-not-found]
    import e00677_fold as fold  # ty: ignore[import-not-found]

    REFIT_TIME: Final[datetime] = datetime.fromisoformat(os.environ["E00786_REFIT_TIME"])
    assert REFIT_TIME.tzinfo is not None
    fold.FINAL_START = REFIT_TIME  # ty: ignore[invalid-assignment]
    _first_of_month_refit_of = prep.refit_of

    def refit_of(*, month: str) -> datetime:
        """Return the refit time for the fold's month, and the first of the month for any other month.

        `e00397_prep.refit_of` feeds `e00510_common.month_start`, which every cut-off of experiments
        510, 559, 574, and 511 derives from: the base rows, standardiser, pre-training, step 2, and
        the day suffix of the fine-tune file names.
        """
        return REFIT_TIME if month == fold.FINAL_MONTH else _first_of_month_refit_of(month=month)

    prep.refit_of = refit_of  # ty: ignore[invalid-assignment]
    if os.environ.get("E00786_TEST_FROM"):
        # The prediction pass of `e00786_capture.py` scores origins from the first of the month, which
        # are before the refit time, so the test rows alone use the first-of-month start.
        _build_test = data.build_test

        def build_test(*, month, standardiser):
            prep.refit_of = _first_of_month_refit_of  # ty: ignore[invalid-assignment]
            try:
                return _build_test(month=month, standardiser=standardiser)
            finally:
                prep.refit_of = refit_of  # ty: ignore[invalid-assignment]

        data.build_test = build_test

        TEST_FROM: Final[datetime] = datetime.fromisoformat(os.environ["E00786_TEST_FROM"]).replace(
            tzinfo=UTC
        )
        _install = fold.install

        def install(e, *, months, reference_month=None):
            """Install the fold, then open the scored window at TEST_FROM instead of the refit time."""
            _install(e, months=months, reference_month=reference_month)
            if fold.is_final(months=months):
                inner = e.k.window_of

                def window_of(*, month, cadence, index):
                    if month == fold.FINAL_MONTH:
                        return e.c.us(t=TEST_FROM), e.c.us(t=fold.FINAL_STOP)
                    return inner(month=month, cadence=cadence, index=index)

                e.k.window_of = window_of

        fold.install = install  # ty: ignore[invalid-assignment]
    print("E00786 refit time", REFIT_TIME, flush=True)

if os.environ.get("E00704_ARM"):
    import e00704_arm as arm  # ty: ignore[import-not-found]

    arm.TABLES = INPUTS / f"trailing437_{arm.ARM}"  # ty: ignore[invalid-assignment]
