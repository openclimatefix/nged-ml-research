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
  arrays for a path inside `MARKER_DIR`. The four other modules that call `np.load` on a path built
  from `RAW_DIR / "summary"` (`e00510_common`, `e00397_prep`, `e00422_prep`, `e00418_prep`) get the
  same proxy, which forwards every read outside `MARKER_DIR` to numpy. A Primary whose back-fill
  holds no rows (D15 and D18) keeps its extended rows alone.
- **`install`** points `prep.RAW_DIR` at `MARKER_DIR` (a folder of empty stub files, so `exists()` holds),
  sets `prep.WINDOW_DAYS` and `e00510_common.WINDOW_DAYS` to the arm's window, points experiment 437's
  trailing-column tables and experiment 560's expected-input cache at this experiment's own folders,
  and points the run summaries at `work/ens_summary_long/` (symlinks to both sources).
- **CAMS-free inputs.** `patch_cams_zero` makes experiment 437's pre-training rows carry 0.0 in
  `cams_prev_day_mean` and `cams_prev_day_csi` and lets `table_path` read only experiment 704's
  `drop` tables or the long tables. `use_drop_tables` points the 730-day window and the gate at
  experiment 704's `drop` tables, and `install` asserts that the long tables hold zeros in both
  columns (`zerocams` rewrites tables that hold real values).
- **`summaries`** writes the symlink folder. **`coverage`** prints, for each cache that the pipeline
  reads by run (the raw rows, experiment 437's trailing tables, the expected-input table), the first
  run it covers, so a missing back-fill table is found before a fit. **`build437`** builds experiment
  437's B1 trailing tables for the long summary folder with experiment 437's own code (CPU).

Usage: `python e00752_longwindow.py {summaries|coverage|build437|zerocams|check}`. PYTHONPATH: source
`ml-experiments/00524*/env.sh` from the worktree root.
"""

import argparse
import importlib
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Final

import numpy as np
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SLUG: Final = "00752-temperature-history-features-for-primary-demand-in-cold-snaps"
INPUTS: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG / "inputs"
"""The long-window inputs always live in experiment 752's own data folder, also in a smoke run (whose `E00677_ROOT` is a scratch folder)."""
MARKER_DIR: Final[Path] = INPUTS / "raw_long"
"""A folder of empty stub files; reads under it are answered by `MergedRaw`."""
SUMMARY_LONG: Final[Path] = INPUTS / "ens_summary_long"
TRAILING_LONG: Final[Path] = INPUTS / "trailing437_long"
W560_LONG: Final[Path] = INPUTS / "w560_long"
BACKFILL_RAW: Final[Path] = (
    next(ML_EXPERIMENTS_DATA_DIR.glob("00707-*")) / "work" / "backfill" / "raw" / "summary"
)
MAIN_RAW_KEYS: Final = ("x", "y", "valid", "origin", "lead")
CAMS_COLUMNS: Final = ("cams_prev_day_mean", "cams_prev_day_csi")
DROP_TABLES: Final[Path] = (
    next(ML_EXPERIMENTS_DATA_DIR.glob("00704-*")) / "inputs" / "trailing437_drop"
)
"""Experiment 704's `drop` tables: experiment 667's trailing tables with both CAMS columns at 0.0."""
CAMS_MODULES: Final = ("e00510_common", "e00397_prep", "e00422_prep", "e00418_prep")
"""Modules that call `np.load` on a path built from `RAW_DIR / "summary"`; `install` swaps their `np` too."""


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
            ValueError: If the two sources have different feature widths or share a run. A Primary
                whose back-fill holds no rows (D15 and D18 have no cleaned power before 2025-03-01)
                keeps its extended rows alone.
        """
        if site in self._cache:
            return self._cache[site]
        old = np.load(BACKFILL_RAW / f"{site}.npz")
        new = np.load(self.main_dir / "summary" / f"{site}.npz")
        if old["x"].shape[1] != new["x"].shape[1]:
            msg = f"{site}: feature widths differ: {old['x'].shape[1]} and {new['x'].shape[1]}"
            raise ValueError(msg)
        if len(old["origin"]) and old["origin"].max() >= new["origin"].min():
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

    def save(self, file: Any, arr: Any, *args: Any, **kwargs: Any) -> None:
        """Write a `.npy` file atomically: to a temporary name in the same folder, then rename."""
        path = Path(str(file))
        if path.suffix != ".npy":
            path = path.with_name(path.name + ".npy")
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("wb") as handle:
            np.save(handle, arr, *args, **kwargs)
        tmp.replace(path)

    def __getattr__(self, name: str) -> Any:
        """Forward every other attribute to numpy."""
        return getattr(np, name)


EXPECTED_667: Final[Path] = (
    next(ML_EXPERIMENTS_DATA_DIR.glob("00667-*")) / "inputs" / "w560" / "expected"
)
"""Experiment 667's expected-input cache; read only."""


def copy_expected_pre() -> None:
    """Copy experiment 667's pseudo-run (`pre`) expected-input arrays into this experiment's cache.

    The `pre` table is built from ERA5/CAMS pseudo-runs and does not depend on the ENS window, so
    experiment 667's arrays are valid here. Each file is written to a temporary name and renamed.
    """
    target = W560_LONG / "expected"
    target.mkdir(parents=True, exist_ok=True)
    for name in ("expected_pre_cols.npy", "expected_pre_origin.npy"):
        if (target / name).exists():
            continue
        tmp = target / (name + ".tmp")
        shutil.copyfile(EXPECTED_667 / name, tmp)
        tmp.replace(target / name)
        print("copied", EXPECTED_667 / name, "to", target / name, flush=True)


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
    copy_expected_pre()
    data.np = proxy  # ty: ignore[invalid-assignment]
    d560.np = proxy  # ty: ignore[invalid-assignment]
    for name in CAMS_MODULES:  # the proxy forwards everything but a read under MARKER_DIR to numpy
        module = importlib.import_module(name)
        if hasattr(module, "np"):
            setattr(module, "np", proxy)  # noqa: B010
    e.prep.RAW_DIR = MARKER_DIR
    e.prep.WINDOW_DAYS = window_days
    c510.WINDOW_DAYS = window_days
    e.c.WINDOW_DAYS = window_days
    e.prep.SUMMARY_DIR = SUMMARY_LONG
    f437.TRAILING_DIR = TRAILING_LONG
    e.W560 = W560_LONG
    assert_cams_zero(folder=TRAILING_LONG)
    patch_cams_zero()


def assert_cams_zero(*, folder: Path) -> None:
    """Raise unless both CAMS columns are exactly 0.0 in every table of `folder` (16 Primaries)."""
    import polars as pl

    files = sorted(folder.glob("*.parquet"))
    assert len(files) == 16, (str(folder), len(files))
    for path in files:
        c = pl.read_parquet(path, columns=list(CAMS_COLUMNS))
        assert c.height and all(c[n].cast(pl.Float64).abs().max() == 0.0 for n in CAMS_COLUMNS), (
            "the CAMS columns are not zero",
            str(path),
        )
    print("CAMS columns are zero in all", len(files), "tables of", folder, flush=True)


def patch_cams_zero() -> None:
    """Make experiment 437's pre-training rows and table reads CAMS-free, as experiment 704's `drop` arm does.

    `pretrain_extras` returns 0.0 for `cams_prev_day_mean` and `cams_prev_day_csi`, and `table_path`
    refuses a folder other than experiment 704's `drop` tables or this experiment's long tables.
    Experiment 704's own patch cannot be imported: its `table_path` insists on its own folder.
    """
    import e00437_features as f437  # ty: ignore[unresolved-import]
    import numpy as np_

    original = f437.pretrain_extras
    original_path = f437.table_path
    printed: list[bool] = []

    def pretrain_extras(
        *,
        row: dict,
        dense: dict,
        columns: tuple[str, ...],
        valid_us: Any,
        origin_us: Any,
        max_steps: int,
    ) -> Any:
        """Return experiment 437's pre-training columns with the two CAMS columns at 0.0."""
        here = [k for k, c in enumerate(columns) if c in CAMS_COLUMNS]
        out = np_.zeros((len(valid_us), len(columns)), dtype=np_.float32)
        rest = [k for k, c in enumerate(columns) if c not in CAMS_COLUMNS]
        if rest:
            out[:, rest] = original(
                row=row, dense=dense, columns=tuple(columns[k] for k in rest),
                valid_us=valid_us, origin_us=origin_us, max_steps=max_steps,
            )  # fmt: skip
        if here and not printed:
            printed.append(True)
            print("E752 CAMS-free pretrain example", row["site"], {columns[k]: out[:3, k].tolist() for k in here}, flush=True)  # fmt: skip
        return out

    def table_path(*, site: str) -> Path:
        """Return a Primary's table path, refusing any folder but a CAMS-free one."""
        assert f437.TRAILING_DIR in (DROP_TABLES, TRAILING_LONG), (
            f"table read from {f437.TRAILING_DIR}"
        )
        return original_path(site=site)

    f437.pretrain_extras = pretrain_extras
    f437.table_path = table_path


def use_drop_tables() -> None:
    """Point experiment 437's table reads at experiment 704's `drop` tables (the 730-day window and the gate)."""
    import e00437_features as f437  # ty: ignore[unresolved-import]

    assert_cams_zero(folder=DROP_TABLES)
    f437.TRAILING_DIR = DROP_TABLES
    patch_cams_zero()


def zero_cams_in_long_tables() -> None:
    """Rewrite each long table with both CAMS columns at 0.0 (every other column unchanged), atomically."""
    import polars as pl

    for path in sorted(TRAILING_LONG.glob("*.parquet")):
        table = pl.read_parquet(path)
        zeroed = table.with_columns(*(pl.lit(0.0, dtype=pl.Float32).alias(c) for c in CAMS_COLUMNS))
        assert zeroed.drop(CAMS_COLUMNS).equals(table.drop(CAMS_COLUMNS))
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        zeroed.write_parquet(tmp)
        tmp.rename(path)
        print(path.name, "CAMS columns zeroed;", table.height, "rows", flush=True)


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
        table = f437.site_table(row=row, local_date=local_date, daily=daily).with_columns(
            *(pl.lit(0.0, dtype=pl.Float32).alias(c) for c in CAMS_COLUMNS)
        )  # CAMS-free inference, as experiment 704's `drop` tables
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
    p.add_argument("command", choices=("summaries", "coverage", "build437", "zerocams", "check"))
    a = p.parse_args()
    if a.command == "summaries":
        print("links", write_summary_links())
    elif a.command == "coverage":
        coverage()
    elif a.command == "build437":
        build437()
    elif a.command == "zerocams":
        zero_cams_in_long_tables()
        assert_cams_zero(folder=TRAILING_LONG)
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
