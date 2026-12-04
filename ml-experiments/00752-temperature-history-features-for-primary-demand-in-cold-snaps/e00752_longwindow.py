# ruff: noqa: E501, PT018
"""Experiment 752: the longer ENS window, filled from experiment 707's back-fill (inputs, no fit).

README. Experiment 677's pipeline reads each Primary's ENS rows from `prep.RAW_DIR/summary/<site>.npz`
(rows of the runs from 2024-04-01) and keeps the rows whose valid time is within `WINDOW_DAYS` of the
refit (730 days). Every arm of experiment 752 trains stages 2 and 3 on a longer window (see
`e00752_arms.window_days`), so the pipeline has to read rows of the runs from 2020-10-15 as well.

- **`MergedRaw`** returns, for a site, the concatenation of experiment 707's back-filled raw rows
  (runs 2020-10-15 to 2024-03-31, `work/backfill/raw/summary/<site>.npz`) and experiment 677's
  extended raw rows (runs from 2024-04-01), with keys `x`, `y`, `valid`, `origin`, `lead`. It
  asserts that the two sources have the same 46 feature columns and no run in common. No merged file
  is written (the two sources are 4.4 GB), so `install` replaces the `np` name of the two modules
  that read the files (`e00428_data` and `e00560_data`) with a proxy whose `load` returns the merged
  arrays for a path inside `MARKER_DIR`.
- **`install`** points `prep.RAW_DIR` at `MARKER_DIR` (a folder of empty stub files, so `exists()` holds),
  sets `prep.WINDOW_DAYS` and `e00510_common.WINDOW_DAYS` to the arm's window, points experiment 437's
  trailing-column tables and experiment 560's expected-input cache at this experiment's own folders,
  and points the run summaries at `work/ens_summary_long/` (symlinks to both sources).
- **`summaries`** writes the symlink folder. **`coverage`** prints, for each cache that the pipeline
  reads by run (the raw rows, experiment 437's trailing tables, the expected-input table), the first
  run it covers, so a missing back-fill table is found before a fit. **`build437`** builds experiment
  437's B1 trailing tables for the long summary folder with experiment 437's own code (CPU).

Usage: `python e00752_longwindow.py {summaries|coverage|build437|check}`. PYTHONPATH: source
`ml-experiments/00524*/env.sh` from the worktree root.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Final

import numpy as np
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SLUG: Final = "00752-temperature-history-features-for-primary-demand-in-cold-snaps"
ROOT: Final[Path] = Path(os.environ.get("E00677_ROOT") or ML_EXPERIMENTS_DATA_DIR / SLUG)
INPUTS: Final[Path] = ROOT / "inputs"
MARKER_DIR: Final[Path] = INPUTS / "raw_long"
"""A folder of empty stub files; reads under it are answered by `MergedRaw`."""
SUMMARY_LONG: Final[Path] = INPUTS / "ens_summary_long"
TRAILING_LONG: Final[Path] = INPUTS / "trailing437_long"
W560_LONG: Final[Path] = INPUTS / "w560_long"
BACKFILL_RAW: Final[Path] = (
    next(ML_EXPERIMENTS_DATA_DIR.glob("00707-*")) / "work" / "backfill" / "raw" / "summary"
)
MAIN_RAW_KEYS: Final = ("x", "y", "valid", "origin", "lead")


class MergedRaw:
    """Per-site concatenation of the back-filled and the extended raw ENS rows."""

    def __init__(self, *, main_dir: Path) -> None:
        """Remember the folder of experiment 677's extended raw rows."""
        self.main_dir = main_dir
        self._cache: dict[str, dict[str, np.ndarray]] = {}

    def load(self, *, site: str) -> dict[str, np.ndarray]:
        """Return the merged arrays of a site.

        Args:
            site: The Primary's site name, such as `D2`.

        Returns:
            The arrays `x`, `y`, `valid`, `origin`, `lead`, sorted by origin and valid time.

        Raises:
            ValueError: If the two sources have different feature widths or share a run.
        """
        if site in self._cache:
            return self._cache[site]
        old = np.load(BACKFILL_RAW / f"{site}.npz")
        new = np.load(self.main_dir / "summary" / f"{site}.npz")
        if old["x"].shape[1] != new["x"].shape[1]:
            msg = f"{site}: feature widths differ: {old['x'].shape[1]} and {new['x'].shape[1]}"
            raise ValueError(msg)
        if old["origin"].max() >= new["origin"].min():
            msg = f"{site}: the back-fill and the extended rows share a run"
            raise ValueError(msg)
        merged = {k: np.concatenate([old[k], new[k]]) for k in MAIN_RAW_KEYS}
        order = np.lexsort((merged["valid"], merged["origin"]))
        merged = {k: v[order] for k, v in merged.items()}
        self._cache = {site: merged}  # keep one site at a time: a site is about 280 MB
        return merged


class NpProxy:
    """Stands in for `numpy` in a module: `load` answers reads under `MARKER_DIR`, everything else is numpy's."""

    def __init__(self, *, merged: MergedRaw) -> None:
        """Remember the merged reader."""
        self._merged = merged

    def load(self, file: Any, *args: Any, **kwargs: Any) -> Any:
        """Return merged rows for a stub path, or numpy's own load."""
        path = Path(str(file))
        if MARKER_DIR in path.parents and path.suffix == ".npz":
            return self._merged.load(site=path.stem)
        return np.load(file, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        """Forward every other attribute to numpy."""
        return getattr(np, name)


def write_stubs() -> None:
    """Create the stub folder (empty files named like the real ones)."""
    (MARKER_DIR / "summary").mkdir(parents=True, exist_ok=True)
    for path in sorted(BACKFILL_RAW.glob("D*.npz")):
        (MARKER_DIR / "summary" / path.name).touch()


def write_summary_links() -> int:
    """Symlink every run summary of both sources into `SUMMARY_LONG`; return the number of links."""
    import e00752_features as f

    SUMMARY_LONG.mkdir(parents=True, exist_ok=True)
    n = 0
    for day, path in f.run_files():
        link = SUMMARY_LONG / f"init={day:%Y-%m-%d}.parquet"
        if not link.is_symlink():
            link.symlink_to(path)
        n += 1
    return n


def install(*, e: Any, window_days: int) -> None:
    """Patch experiment 574's (patched) module `e` to read the long window.

    Args:
        e: The module of experiment 574 after experiment 677's `fold.install` has run.
        window_days: Days before the refit at which the ENS window starts.
    """
    import e00428_data as data  # ty: ignore[unresolved-import]
    import e00437_features as f437  # ty: ignore[unresolved-import]
    import e00510_common as c510  # ty: ignore[unresolved-import]
    import e00560_data as d560  # ty: ignore[unresolved-import]

    main_dir = Path(e.prep.RAW_DIR) / ("summary")
    merged = MergedRaw(main_dir=main_dir.parent)
    proxy = NpProxy(merged=merged)
    write_stubs()
    data.np = proxy  # ty: ignore[invalid-assignment]
    d560.np = proxy  # ty: ignore[invalid-assignment]
    e.prep.RAW_DIR = MARKER_DIR
    e.prep.WINDOW_DAYS = window_days
    c510.WINDOW_DAYS = window_days
    e.c.WINDOW_DAYS = window_days
    e.prep.SUMMARY_DIR = SUMMARY_LONG
    f437.TRAILING_DIR = TRAILING_LONG
    e.W560 = W560_LONG


def coverage() -> None:
    """Print the first run that each by-run cache covers."""
    import polars as pl

    for folder, name in ((BACKFILL_RAW, "back-fill raw rows"),):
        z = np.load(folder / "D2.npz")
        print(name, "first valid", np.datetime64(int(z["valid"].min()), "us"))
    if TRAILING_LONG.exists():
        first = pl.read_parquet(next(iter(sorted(TRAILING_LONG.glob("*.parquet"))))).select(
            pl.col("origin_us").min()
        )
        print("trailing tables (long)", first)
    else:
        print("trailing tables (long): not built")
    old = next(ML_EXPERIMENTS_DATA_DIR.glob("00620-*")) / "inputs" / "trailing437"
    if old.exists():
        first = pl.read_parquet(next(iter(sorted(old.glob("*.parquet"))))).select(
            pl.col("origin_us").min()
        )
        print("experiment 620/677 trailing tables first origin", first)


def build437() -> None:
    """Build experiment 437's trailing tables for the long summary folder."""
    import e00087_common as common  # ty: ignore[unresolved-import]
    import e00397_prep as prep  # ty: ignore[unresolved-import]
    import e00437_features as f437  # ty: ignore[unresolved-import]
    import e00677_extend as ext  # ty: ignore[unresolved-import]
    import polars as pl

    def load_summary(*, series_id: int) -> pl.DataFrame:
        """Return one series' summaries over both sources, without the back-fill's `nwp_init_time`."""
        return (
            pl.scan_parquet(SUMMARY_LONG / "init=*.parquet", missing_columns="insert")
            .filter(pl.col("time_series_id") == series_id)
            .drop("nwp_init_time")
            .collect()
        )

    ext.redirect()
    prep.SUMMARY_DIR = SUMMARY_LONG
    prep.load_summary = load_summary
    f437.TRAILING_DIR = TRAILING_LONG
    assert common.GRID_END.year == 2026
    # B1 holds the bundles T and S only. The long window reaches back before the school, price, and
    # national-demand tables begin, and before CAMS begins, so those columns are not required here:
    # the C bundle is not read, and the two CAMS columns are zero in every arm (CAMS-free inference).
    must_hold = [
        c for c in (*f437.BUNDLES["T"], *f437.BUNDLES["S"]) if not c.startswith("cams_prev_day")
    ]
    local_date = f437.local_date_codes()
    daily = {"school": f437.school_columns(), "national": f437.national_daily()}
    TRAILING_LONG.mkdir(parents=True, exist_ok=True)
    for row in prep.primaries().iter_rows(named=True):
        target = f437.table_path(site=row["site"])
        if target.exists():
            print(f"{row['site']}: exists", flush=True)
            continue
        table = f437.site_table(row=row, local_date=local_date, daily=daily)
        bad = {
            c: table[c].null_count() + int(table[c].is_nan().sum())
            for c in must_hold
            if table[c].null_count() + int(table[c].is_nan().sum())
        }
        if bad:
            msg = f"{row['site']}: B1 columns with missing values: {bad}"
            raise ValueError(msg)
        tmp = target.with_name(f"{target.name}.{os.getpid()}.tmp")
        table.write_parquet(tmp)
        tmp.rename(target)
        print(f"{row['site']}: {table.height:,} rows", flush=True)


def main() -> None:
    """Run one command."""
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("summaries", "coverage", "build437", "check"))
    a = p.parse_args()
    if a.command == "summaries":
        print("links", write_summary_links())
    elif a.command == "coverage":
        coverage()
    elif a.command == "build437":
        build437()
    else:
        main_dir = next(ML_EXPERIMENTS_DATA_DIR.glob("00667-*")) / "inputs" / "raw"
        merged = MergedRaw(main_dir=main_dir).load(site="D2")
        origin, valid = merged["origin"], merged["valid"]
        assert (np.diff(origin) >= 0).all() and (valid > origin).all()
        print(
            "D2 merged rows",
            len(origin),
            "first origin",
            np.datetime64(int(origin[0]), "us"),
            "last",
            np.datetime64(int(origin[-1]), "us"),
        )
        print("distinct runs", len(np.unique(origin)))


if __name__ == "__main__":
    sys.exit(main())
