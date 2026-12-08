# ruff: noqa: E501, PT018
"""Experiment 752: the 16 columns of any row, for the arms TH and THP, from the stored tables.

README. `ThSource` reads the tables that `e00752_build.py` wrote and returns, for rows given by
Primary, origin grid index, and valid-time grid index, the raw 16 columns (`stage1_raw` for ERA5
pseudo-run rows, `ens_raw` for ENS rows), and the columns standardised with a fold's statistics
(`scale`). The statistics are the mean and standard deviation of the fold's stage-1 rows, as
experiment 569's `Extras.fit` does for B1; a missing value reads 0 after standardising.

**The arm THP takes each row's columns from a donor day.** `donor_shifts` (in `e00752_features`)
gives each local day a donor in the same calendar month from a different heating season (or, with
none, at least 14 days away), among the days that lie before the fold's refit. The row's origin and
valid time both move by the whole-day shift. A row whose shifted origin has no stored run, or whose
shifted valid time lies outside the table, takes the next attempt's donor (up to `MAX_ATTEMPTS`); a
row that still has none reads NaN (0 after standardising) and is counted in `unfilled`. The arm TH
never shifts.

The real columns are used for the statistics in both arms, so THP has TH's scale.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import e00752_features as f
import numpy as np

MAX_ATTEMPTS: Final = 4
"""Donor draws tried per row before a row reads missing."""
FIRST_DONOR_DAY: Final = datetime(2019, 10, 1, tzinfo=UTC)
FIRST_DONOR_DAY_ENS: Final = datetime(2020, 11, 15, tzinfo=UTC)
"""The earliest donor days: a month after the data begins, so that every window holds some history."""
DAY_STEPS: Final = f.STEPS_PER_DAY


def _day_code(*, when: datetime) -> int:
    """Return the days since the epoch of a UTC datetime's date."""
    return (when.date() - datetime(1970, 1, 1, tzinfo=UTC).date()).days


class ThSource:
    """The stored columns for one arm and one fold."""

    def __init__(self, *, arm: str, refit: datetime, folder: Path | None = None) -> None:
        """Open the tables.

        Args:
            arm: `TH` (real columns) or `THP` (donor-day columns).
            refit: The fold's refit time (the first day of the refit month, 00:00 UTC).
            folder: The feature folder; defaults to `e00752_features.table_dir()`.
        """
        assert arm in {"TH", "THP"}, arm
        self.arm, self.refit = arm, refit
        folder = folder or f.table_dir()
        self.era5 = np.load(folder / "era5_grid_table.npy", mmap_mode="r")
        self.origins = np.load(folder / "runs_origins.npy")
        self.run_tables = [
            np.load(folder / f"run_table_P{k}.npy", mmap_mode="r")
            for k in range(self.era5.shape[0])
        ]
        self.cal = f.calendar()
        refit_idx = int((refit - f.GRID_START).total_seconds() // 1800)
        self.refit_idx = refit_idx
        codes = np.unique(self.cal.day_code[: refit_idx - DAY_STEPS])
        self.allowed_era5 = codes[codes >= _day_code(when=FIRST_DONOR_DAY)]
        self.allowed_ens = codes[codes >= _day_code(when=FIRST_DONOR_DAY_ENS)]
        self.unfilled = {"stage1": 0, "ens": 0}
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    # --- donors -------------------------------------------------------------------------------

    def _shifts(self, *, valid_idx: np.ndarray, allowed: np.ndarray, attempt: int) -> np.ndarray:
        """Return the whole-day shift, in half-hours, of each row's donor (NaN where none)."""
        codes = self.cal.day_code[valid_idx]
        uniq, inv = np.unique(codes, return_inverse=True)
        per_day = f.donor_shifts(codes=uniq, allowed=allowed, attempt=attempt)
        return per_day[inv] * DAY_STEPS

    # --- ERA5 rows (stage 1) ------------------------------------------------------------------

    def stage1_raw(
        self, *, primary: np.ndarray, target_idx: np.ndarray, real: bool | None = None
    ) -> np.ndarray:
        """Return the raw columns of ERA5 pseudo-run rows, shape (rows, 16) float32.

        Args:
            primary: Primary index of each row.
            target_idx: Grid index of each row's valid time.
            real: Force the real columns (for the statistics); defaults to the arm's choice.

        Returns:
            The columns; a THP row without a donor reads NaN.
        """
        primary, target_idx = np.asarray(primary), np.asarray(target_idx, dtype=np.int64)
        if self.arm == "TH" or real:
            return np.asarray(self.era5[primary, target_idx])
        out = np.full((len(primary), f.N_TH), np.nan, dtype=np.float32)
        todo = np.ones(len(primary), dtype=bool)
        for attempt in range(MAX_ATTEMPTS):
            idx = np.flatnonzero(todo)
            if not len(idx):
                break
            shift = self._shifts(
                valid_idx=target_idx[idx], allowed=self.allowed_era5, attempt=attempt
            )
            moved = target_idx[idx] + np.nan_to_num(shift, nan=0).astype(np.int64)
            ok = np.isfinite(shift) & (moved >= 0) & (moved < self.refit_idx - DAY_STEPS)
            sel = idx[ok]
            out[sel] = self.era5[primary[sel], moved[ok]]
            todo[sel] = False
        self.unfilled["stage1"] += int(todo.sum())
        return out

    # --- ENS rows (stages 2 and 3, scoring) ---------------------------------------------------

    def _ens_lookup(
        self, *, primary: np.ndarray, origin_idx: np.ndarray, valid_idx: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the run index and step of each row, and a mask of rows that have a stored run."""
        run = np.searchsorted(self.origins, origin_idx)
        run = np.minimum(run, len(self.origins) - 1)
        step = valid_idx - origin_idx - 1
        ok = (self.origins[run] == origin_idx) & (step >= 0) & (step < f.RUN_STEPS)
        return run, np.where(ok, step, 0), ok  # ty: ignore[invalid-explicit-return]

    def _gather(
        self, *, primary: np.ndarray, run: np.ndarray, step: np.ndarray, sel: np.ndarray
    ) -> np.ndarray:
        """Read rows `sel` from the per-Primary tables."""
        out = np.empty((len(sel), f.N_TH), dtype=np.float32)
        for k in np.unique(primary[sel]):
            m = primary[sel] == k
            out[m] = self.run_tables[int(k)][run[sel][m], step[sel][m]]
        return out

    def ens_raw(
        self,
        *,
        primary: np.ndarray,
        origin_idx: np.ndarray,
        valid_idx: np.ndarray,
        real: bool | None = None,
    ) -> np.ndarray:
        """Return the raw columns of ENS rows, shape (rows, 16) float32.

        Args:
            primary: Primary index of each row.
            origin_idx: Grid index of each row's origin (its run's 09:00 UTC).
            valid_idx: Grid index of each row's valid time.
            real: Force the real columns; defaults to the arm's choice.

        Returns:
            The columns.

        Raises:
            KeyError: If a real row has no stored run (the plan requires a stored run for every row).
        """
        primary = np.asarray(primary)
        origin_idx, valid_idx = (
            np.asarray(origin_idx, dtype=np.int64),
            np.asarray(valid_idx, dtype=np.int64),
        )
        if self.arm == "TH" or real:
            run, step, ok = self._ens_lookup(  # ty: ignore[invalid-assignment]
                primary=primary, origin_idx=origin_idx, valid_idx=valid_idx
            )
            if not ok.all():
                msg = f"{int((~ok).sum())} rows have no stored run, for example origin index {origin_idx[~ok][0]}"
                raise KeyError(msg)
            return self._gather(primary=primary, run=run, step=step, sel=np.arange(len(primary)))
        out = np.full((len(primary), f.N_TH), np.nan, dtype=np.float32)
        todo = np.ones(len(primary), dtype=bool)
        for attempt in range(MAX_ATTEMPTS):
            idx = np.flatnonzero(todo)
            if not len(idx):
                break
            shift = self._shifts(
                valid_idx=valid_idx[idx], allowed=self.allowed_ens, attempt=attempt
            )
            s = np.nan_to_num(shift, nan=0).astype(np.int64)
            run, step, ok = self._ens_lookup(  # ty: ignore[invalid-assignment]
                primary=primary[idx], origin_idx=origin_idx[idx] + s, valid_idx=valid_idx[idx] + s
            )
            ok &= np.isfinite(shift) & (origin_idx[idx] + s < self.refit_idx - DAY_STEPS)
            sel = idx[ok]
            out[sel] = self._gather(
                primary=primary[idx], run=run, step=step, sel=np.flatnonzero(ok)
            )
            todo[sel] = False
        self.unfilled["ens"] += int(todo.sum())
        return out

    # --- standardisation ----------------------------------------------------------------------

    def fit(self, *, raw: np.ndarray) -> None:
        """Set the mean and standard deviation from the fold's stage-1 rows (real columns)."""
        with np.errstate(invalid="ignore"):
            self.mean = np.nanmean(raw.astype(np.float64), axis=0)
            self.std = np.maximum(np.nanstd(raw.astype(np.float64), axis=0), 1e-6)

    def scale(self, *, raw: np.ndarray) -> np.ndarray:
        """Return standardised columns; a missing value reads 0."""
        assert self.mean is not None and self.std is not None, "call fit() or load_stats() first"
        out = (raw.astype(np.float64) - self.mean) / self.std
        return np.where(np.isfinite(out), out, 0.0).astype(np.float32)

    def save_stats(self, *, path: Path) -> None:
        """Write the statistics atomically."""
        path.parent.mkdir(parents=True, exist_ok=True)
        assert self.mean is not None and self.std is not None, "fit the statistics first"
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, mean=self.mean, std=self.std)
        tmp.rename(path)

    def load_stats(self, *, path: Path) -> None:
        """Read the statistics."""
        stored = np.load(path)
        self.mean, self.std = stored["mean"], stored["std"]
