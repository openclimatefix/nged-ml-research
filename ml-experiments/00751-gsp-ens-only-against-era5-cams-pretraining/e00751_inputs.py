"""Experiment 751: extend the ENS-derived inputs of the two grid supply points back to 2020-10-15.

The cached inputs of experiments 740, 669, and 633 for D1 (series 28) and D6 (series 27) start with
the 00:00 UTC ENS run of 2024-04-01. This script builds the same inputs for the runs from
2020-10-15 to 2024-03-31, in this experiment's own data folder, and links experiment 633's 944 run
summaries from 2024-04-01 beside them. It never writes into another experiment's folder.

Every command is idempotent and resumable: an output that exists is skipped, and every file is
written under a `.partial` name and then renamed.

Commands:

- `summaries`: write the mean and standard deviation over the 51 ensemble members of each run's
  weather at the two series' cells, with experiment 707's `run_summary`, into
  `inputs/ens_summary_nodes/init=YYYY-MM-DD.parquet`; then link experiment 633's summaries.
  A run that the NWP table lacks is recorded in `inputs/summaries_missing.json` and is not an
  error. A run whose summary fails `run_summary`'s checks is recorded there too and makes the exit
  status 1.
- `check-summaries`: rebuild the runs of 2024-04-01 to 2024-06-30 into a scratch folder and compare
  every column with experiment 633's stored files; the exit status is 4 if a difference exceeds
  1e-4.
- `rows`: write `inputs/raw/summary/{D1,D6}.npz`, the training matrices: rows rebuilt with
  experiment 633's `e00633_nodes.build_site` for origins before 2024-04-01, then experiment 633's
  own stored rows from 2024-04-01, copied unchanged. The rebuilt rows from 2024-04-01 are compared
  with the stored rows in both directions, and the exit status is 4 if a row has no twin or a
  value differs by more than 1e-5 of its column's largest absolute value.
- `trailing`: write `inputs/trailing437_nodes/{D1,D6}.parquet`, the thermal-lag and solar-gain
  tables, with experiment 633's `e00633_tables.build`; the exit status is 4 unless every row of
  experiment 633's tables from 2024-04-10 has a twin with equal input columns (exactly, or within
  1e-6 relative).
- `step-check`: experiment 707's ENS step check, at 2023-06-27 and 2024-04-01, on the new
  matrices of D1 and D6.
- `flags`: write `inputs/flagged_keys.parquet`, the `substation_zero` half-hours of the two series
  on the whole grid, in the layout of experiment 398's file, and compare it with experiment 398's.

**Run it with the experiment folders on `PYTHONPATH`** (`source ml-experiments/00524*/env.sh`
builds that path), and set `POLARS_MAX_THREADS=1` and `OMP_NUM_THREADS=1` on the command line:
Polars reads its thread count when it is imported, before any code here can set it, and each worker
of the `summaries` pool inherits the setting.

**The patches of other experiments' module globals are made at call time**, because experiment
633's functions read those globals when they run. Each patch is named where it is made.
"""

import argparse
import json
import multiprocessing
import re
import sys
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import e00397_prep as prep397  # ty: ignore[unresolved-import]
import e00437_features as f437  # ty: ignore[unresolved-import]
import e00622_b1 as b1  # ty: ignore[unresolved-import]
import e00633_common as k633  # ty: ignore[unresolved-import]
import e00633_nodes as nodes633  # ty: ignore[unresolved-import]
import e00633_tables as tables633  # ty: ignore[unresolved-import]
import e00707_common as common707  # ty: ignore[unresolved-import]
import e00707_prep as prep707  # ty: ignore[unresolved-import]
import numpy as np
import polars as pl
from studies.power import CLEANED_POWER_DELTA_URI
from studies.sources import ML_EXPERIMENTS_DATA_DIR

NAME: Final[str] = "00751-gsp-ens-only-against-era5-cams-pretraining"
ROOT: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
INPUTS: Final[Path] = ROOT / "inputs"
SUMMARY_DIR: Final[Path] = INPUTS / "ens_summary_nodes"
RAW_DIR: Final[Path] = INPUTS / "raw"
TRAILING_DIR: Final[Path] = INPUTS / "trailing437_nodes"
FLAGGED_KEYS: Final[Path] = INPUTS / "flagged_keys.parquet"
MISSING_FILE: Final[str] = "summaries_missing.json"

SITES: Final[tuple[str, ...]] = ("D1", "D6")
SERIES_IDS: Final[tuple[int, ...]] = (27, 28)
"""D6 is series 27 and D1 is series 28."""

K633_SUMMARY_DIR: Final[Path] = k633.ROOT / "inputs" / "ens_summary_nodes"
"""Experiment 633's run summaries from 2024-04-01 (four series per file); read only."""
K633_RAW_DIR: Final[Path] = k633.ROOT / "inputs" / "raw" / "summary"
"""Experiment 633's training matrices, whose rows from 2024-04-01 are copied here; read only."""
K633_TRAILING_DIR: Final[Path] = tables633.OUT
"""Experiment 633's thermal-lag and solar-gain tables of its four nodes; read only."""
FLAGGED_KEYS_398: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR
    / "00398-load-shift-event-rescore-without-flagged-zero-actuals"
    / "flagged_keys.parquet"
)
FLAGGED_COMPARE_FIRST: Final[datetime] = datetime(2024, 5, 1, tzinfo=UTC)
FLAGGED_COMPARE_LAST: Final[datetime] = datetime(2026, 3, 5, 23, 59, tzinfo=UTC)
"""The span in which experiment 398's file and the cleaned power table both hold data."""

CHECK_FIRST_RUN: Final[datetime] = datetime(2024, 4, 1, tzinfo=UTC)
CHECK_LAST_RUN: Final[datetime] = datetime(2024, 6, 30, tzinfo=UTC)
SUMMARY_TOLERANCE: Final[float] = 1e-4
ROWS_RTOL: Final[float] = 1e-5
"""The tolerance of a raw-matrix column, relative to the column's largest absolute stored value.

A column of `Float32` values carries a relative rounding error of about 1.2e-7, so 1e-5 is about 80
units in the last place of the column's largest value. An absolute tolerance does not suit every
column: pressure in pascals, near 100,000, has a float32 spacing of 0.0078, while an angle in
radians has a spacing near 1e-7."""
SEAM: Final[datetime] = datetime(2025, 7, 1, tzinfo=UTC)
"""Experiment 633's stored rows hold no row with an origin before this time and a valid time at or
after it, so the rebuilt rows that straddle it have no stored twin."""
SEAM_ROWS: Final[dict[str, int]] = {"D1": 5055, "D6": 5042}
"""The number of rebuilt rows that straddle `SEAM`, per site; the gate expects exactly these."""
STORED_FROM: Final[datetime] = datetime(2024, 4, 1, tzinfo=UTC)
"""The first origin of experiment 633's stored rows; earlier rows are rebuilt here."""
CHECK_FAILED_EXIT: Final[int] = 4
KEY_COLUMNS: Final[tuple[str, ...]] = ("time_series_id", "power_fcst_init_time", "valid_time")
SUMMARY_COLUMNS: Final[tuple[str, ...]] = (
    *KEY_COLUMNS,
    *(f"mean_{w}" for w in common707.WEATHER),
    *(f"std_{w}" for w in common707.WEATHER),
)
"""Experiment 633's per-run file layout, column for column."""
TRAILING_GATE_FROM: Final[datetime] = datetime(2024, 4, 10, tzinfo=UTC)
"""The first origin that the `trailing` gate covers; experiment 633's tables start on 2024-04-01,
and the thermal-lag history of a row before this origin is incomplete there."""
TRAILING_RTOL: Final[float] = 1e-6
"""A twin that is not exactly equal passes if it is within this relative difference."""
MISSING_RUN: Final[datetime] = datetime(2024, 1, 3, tzinfo=UTC)
PARTITION_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"init_time=(\d{4}-\d{2}-\d{2})T00%3A00%3A00"
)
"""A 00:00 UTC run's partition folder; the NWP table percent-encodes the colons."""
BIG_DIFF: Final[float] = 1e12
"""Stands for an infinite difference when a missing value meets a present one."""


# --- shared helpers -----------------------------------------------------------------------------


def atomic_write_parquet(*, frame: pl.DataFrame, target: Path) -> None:
    """Write a parquet file under a `.partial` name, then rename it onto `target`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    frame.write_parquet(partial)
    partial.replace(target)


def run_path(*, folder: Path, run: datetime) -> Path:
    """Return the path of one run's summary file in `folder`."""
    return folder / f"init={run:%Y-%m-%d}.parquet"


def targets() -> pl.DataFrame:
    """Return the D1 and D6 rows of the series table, with the columns `run_summary` needs.

    Experiment 707 builds its targets from the 16 Primaries of the same table; the two grid supply
    points are the rows with `site` D1 and D6.
    """
    table = (
        common707.series_table()
        .filter(pl.col("site").is_in(SITES))
        .select("time_series_id", "h3_res_5", "latitude", "longitude")
        .sort("time_series_id")
    )
    if table["time_series_id"].to_list() != sorted(SERIES_IDS):
        msg = f"expected the series {sorted(SERIES_IDS)}, got {table['time_series_id'].to_list()}"
        raise ValueError(msg)
    return table


def build_run(*, run: datetime, out: Path) -> str:
    """Write one run's summary of D1 and D6 into `out` if absent; return a progress line.

    Args:
        run: The run's `init_time`.
        out: The folder that holds the run's summary file.

    Returns:
        A progress line that gives the run's date and either the rows written and the seconds taken
        or `exists`.

    Raises:
        ValueError: If `run_summary`'s checks fail, or the table has the wrong columns.
    """
    target = run_path(folder=out, run=run)
    if target.exists():
        return f"{run:%Y-%m-%d}: exists"
    started = time.monotonic()
    table = prep707.run_summary(run=run, targets=targets()).drop("nwp_init_time")
    table = table.select(SUMMARY_COLUMNS).sort("time_series_id", "valid_time")
    if table.columns != list(SUMMARY_COLUMNS):
        msg = f"unexpected columns {table.columns}"
        raise ValueError(msg)
    atomic_write_parquet(frame=table, target=target)
    return f"{run:%Y-%m-%d}: {table.height:,} rows, {time.monotonic() - started:.1f} s"


def _build_job(job: tuple[datetime, str]) -> tuple[str, bool]:
    """Run `build_run` for one `(run, out)` pair; return the line and whether the run failed."""
    run, out = job
    try:
        return build_run(run=run, out=Path(out)), False
    except ValueError as error:
        return f"{run:%Y-%m-%d}: FAILED, {error}", True


def build_runs(*, runs: Iterable[datetime], out: Path, workers: int) -> list[str]:
    """Build every run that lacks a file in `out` with a spawn pool; return the failure lines."""
    todo = [run for run in runs if not run_path(folder=out, run=run).exists()]
    print(f"{len(todo)} summaries to write into {out}", flush=True)
    failed: list[str] = []
    if not todo:
        return failed
    started = time.monotonic()
    jobs = [(run, str(out)) for run in todo]
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for done, (line, bad) in enumerate(pool.map(_build_job, jobs), start=1):
            print(line, flush=True)
            if bad:
                failed.append(line)
            if done % 50 == 0:
                rate = (time.monotonic() - started) / done
                print(f"  {done}/{len(todo)} done, {rate:.1f} s per run overall", flush=True)
    print(
        f"wrote {len(todo) - len(failed)} files in {time.monotonic() - started:.0f} s "
        f"({(time.monotonic() - started) / len(todo):.1f} s per run, {workers} workers)",
        flush=True,
    )
    return failed


def runs_in_table() -> set[datetime]:
    """Return the 00:00 UTC runs that have a partition folder in the NWP table.

    Experiment 707's `runs_in_table` is not used: its pattern expects `init_time=...%20` and matches
    nothing in a table whose partition folders read `init_time=...T00%3A00%3A00...`.
    """
    folder = prep707.NWP_TABLE_PATH / f"nwp_model_id={prep707.NWP_MODEL_ID}"
    found = set()
    for path in folder.iterdir():
        match = PARTITION_PATTERN.match(path.name)
        if match is not None:
            found.add(datetime.fromisoformat(match.group(1)).replace(tzinfo=UTC))
    return found


def wanted_runs() -> tuple[list[datetime], list[datetime]]:
    """Return the back-fill runs that the NWP table holds and those it lacks."""
    wanted = prep707.backfill_runs()
    held = runs_in_table()
    return [r for r in wanted if r in held], [r for r in wanted if r not in held]


def link_633(*, out: Path) -> None:
    """Link each of experiment 633's run summaries into `out`, pointing at the resolved file."""
    count = 0
    for source in sorted(K633_SUMMARY_DIR.glob("init=*.parquet")):
        link = out / source.name
        resolved = source.resolve()
        if link.is_symlink():
            if link.resolve() != resolved:
                msg = f"{link} points at {link.resolve()}, not {resolved}"
                raise ValueError(msg)
        elif link.exists():
            msg = f"{link} exists and is not a link"
            raise ValueError(msg)
        else:
            link.symlink_to(resolved)
        count += 1
    print(f"linked {count} of experiment 633's summaries into {out}", flush=True)


def require_complete_summaries() -> None:
    """Exit with status 2 if a run that the NWP table holds, or one of 633's, lacks a summary."""
    present, _ = wanted_runs()
    expected = {p.name for p in K633_SUMMARY_DIR.glob("init=*.parquet")}
    expected |= {run_path(folder=SUMMARY_DIR, run=run).name for run in present}
    held = {p.name for p in SUMMARY_DIR.glob("init=*.parquet")}
    lacking = sorted(expected - held)
    if lacking:
        print(f"{len(lacking)} run summaries are missing, first {lacking[:5]}; run `summaries`")
        raise SystemExit(2)
    print(f"summary folder complete: {len(held)} files", flush=True)


# --- 1. summaries -------------------------------------------------------------------------------


def cmd_summaries(*, args: argparse.Namespace) -> int:
    """Build the back-fill summaries, record missing runs, and link experiment 633's summaries."""
    out = Path(args.out) if args.out else SUMMARY_DIR
    present, missing = wanted_runs()
    print(
        f"back-fill runs {present[0]:%Y-%m-%d} to {present[-1]:%Y-%m-%d}: "
        f"{len(present)} in the NWP table, {len(missing)} missing",
        flush=True,
    )
    for run in missing:
        print(f"  MISSING from the NWP table: {run:%Y-%m-%d}")
    runs = present[: args.limit] if args.limit else present
    failed = build_runs(runs=runs, out=out, workers=args.workers)
    record = {
        "missing_from_nwp_table": [f"{r:%Y-%m-%d}" for r in missing],
        "failed_checks": failed,
    }
    (out.parent / MISSING_FILE).parent.mkdir(parents=True, exist_ok=True)
    (out.parent / MISSING_FILE).write_text(json.dumps(record, indent=2) + "\n")
    if not args.no_links:
        link_633(out=out)
    if failed:
        print(f"{len(failed)} runs failed their checks")
        return 1
    return 0


# --- 2. check-summaries ---------------------------------------------------------------------------


def compare_summaries(*, mine: pl.DataFrame, stored: pl.DataFrame) -> dict[str, float]:
    """Return the maximum absolute difference per weather column between two summary tables.

    Args:
        mine: The summaries this experiment rebuilt.
        stored: Experiment 633's stored summaries.

    Returns:
        The largest absolute difference of each weather column.

    Raises:
        ValueError: If the two tables do not hold the same keys.
    """
    stored = stored.filter(pl.col("time_series_id").is_in(SERIES_IDS))
    joined = mine.join(stored, on=list(KEY_COLUMNS), how="full", suffix="_s", coalesce=True)
    value_columns = [c for c in SUMMARY_COLUMNS if c not in KEY_COLUMNS]
    if mine.height != stored.height or joined.height != mine.height:
        msg = f"key sets differ: mine {mine.height}, stored {stored.height}, joined {joined.height}"
        raise ValueError(msg)
    out = {}
    for column in value_columns:
        a = joined[column].cast(pl.Float64).to_numpy()
        b = joined[f"{column}_s"].cast(pl.Float64).to_numpy()
        both = np.isfinite(a) & np.isfinite(b)
        out[column] = BIG_DIFF if (np.isfinite(a) != np.isfinite(b)).any() else 0.0
        if both.any():
            out[column] = max(out[column], float(np.abs(a[both] - b[both]).max()))
    return out


def cmd_check_summaries(*, args: argparse.Namespace) -> int:
    """Rebuild the runs of 2024-04-01 to 2024-06-30 and compare them with experiment 633's files."""
    scratch = Path(args.out) if args.out else ROOT / "scratch" / "check_summaries"
    days = (CHECK_LAST_RUN - CHECK_FIRST_RUN).days + 1
    runs = [CHECK_FIRST_RUN + timedelta(days=i) for i in range(days)]
    if args.limit:
        runs = runs[: args.limit]
    failed = build_runs(runs=runs, out=scratch, workers=args.workers)
    if failed:
        return 1
    worst = dict.fromkeys(SUMMARY_COLUMNS[len(KEY_COLUMNS) :], 0.0)
    for run in runs:
        mine = pl.read_parquet(run_path(folder=scratch, run=run))
        stored = pl.read_parquet(run_path(folder=K633_SUMMARY_DIR, run=run))
        if list(stored.columns) != list(SUMMARY_COLUMNS):
            print(f"{run:%Y-%m-%d}: experiment 633's columns differ from the layout")
            return CHECK_FAILED_EXIT
        for column, value in compare_summaries(mine=mine, stored=stored).items():
            worst[column] = max(worst[column], value)
    print(f"max absolute difference from experiment 633's files over {len(runs)} runs:")
    for column, value in worst.items():
        status = "ok" if value <= SUMMARY_TOLERANCE else "FAIL"
        print(f"  {column:34s} {value:12.3e}  {status}")
    if max(worst.values()) > SUMMARY_TOLERANCE:
        print(f"known-answer check FAILED: a column differs by more than {SUMMARY_TOLERANCE}")
        return CHECK_FAILED_EXIT
    print("known-answer check passed")
    return 0


# --- 3. rows ----------------------------------------------------------------------------------


def install_rows_patches() -> None:
    """Point experiment 633's row builder at this experiment's summaries.

    Each assignment replaces a module global that a function of experiment 633 reads when it runs.
    """
    # e00633_common.py:45-49: sets the grid end (2026-11-10) and the observed-power and ERA5 files
    # that `build_site` loads through `e00087_fit_demand._series_and_arrays`.
    k633.redirect()
    # e00633_nodes.py:98: `build_site` scans `prep.SUMMARY_DIR`, which is `e00397_prep.SUMMARY_DIR`.
    prep397.SUMMARY_DIR = SUMMARY_DIR
    # e00633_nodes.py:123: with the flag set, `build_site` returns every rebuilt row. Left False it
    # keeps only rows after experiment 564's last origin, so every row before 2024-06-30 is lost.
    nodes633.CHECK_OVERLAP = True
    # e00633_nodes.py:34-36: `NODES` is read by `raw`, `check_raw` and `check_overlap`, and `OUT`
    # and `RAW` by `raw` and `check_overlap`. `build_site` reads none of them; they are patched so
    # that no experiment 633 entry point can write into experiment 633's folder from this process.
    nodes633.NODES = SITES
    nodes633.OUT = SUMMARY_DIR
    nodes633.RAW = RAW_DIR / "summary"


def overlap_report(*, site: str, rebuilt: dict, stored: dict) -> dict:
    """Compare the rebuilt rows with experiment 633's stored rows from the cut-over, key by key.

    Both sets are restricted to origins from `STORED_FROM`. A row of either set with no twin in the
    other is counted, and every twin's `x`, `y`, and `lead` are compared with a per-column
    tolerance of `ROWS_RTOL` times the column's largest absolute stored value.

    Args:
        site: The site name, `D1` or `D6`.
        rebuilt: The rebuilt rows' arrays.
        stored: Experiment 633's stored rows' arrays.

    Returns:
        The row counts, the unmatched counts in both directions, the number of values beyond the
        tolerance, and the worst difference relative to each column's scale.
    """
    cut = int(STORED_FROM.timestamp() * 1_000_000)
    new_part = {key: value[rebuilt["origin"] >= cut] for key, value in rebuilt.items()}
    old_keys, new_keys = nodes633.row_key(stored), nodes633.row_key(new_part)
    order = np.argsort(old_keys)
    sorted_old = old_keys[order]
    position = np.clip(np.searchsorted(sorted_old, new_keys), 0, len(old_keys) - 1)
    hit = sorted_old[position] == new_keys
    new_rows, old_rows = np.nonzero(hit)[0], order[position[hit]]
    beyond, worst_relative = 0, {}
    for column in ("x", "y", "lead"):
        a = new_part[column][new_rows].astype(np.float64)
        b = stored[column][old_rows].astype(np.float64)
        scale = np.nanmax(np.abs(b), axis=0)
        beyond += int((np.isnan(a) != np.isnan(b)).sum())
        difference = np.abs(a - b)
        beyond += int((difference > ROWS_RTOL * scale).sum())
        worst_relative[column] = float(
            np.nanmax(difference / np.where(scale > 0, scale, 1.0)) if len(new_rows) else 0.0
        )
    seam = int(SEAM.timestamp() * 1_000_000)
    straddles = (new_part["origin"] < seam) & (new_part["valid"] >= seam)
    unmatched = ~hit
    seam_rows = {
        "straddling_rows_in_rebuilt": int(straddles.sum()),
        "expected": SEAM_ROWS[site],
        "unmatched_rows_that_straddle": int((unmatched & straddles).sum()),
        "unmatched_rows_that_do_not_straddle": int((unmatched & ~straddles).sum()),
        "straddling_rows_with_a_stored_twin": int((hit & straddles).sum()),
        "stored_rows_that_straddle": int(
            ((stored["origin"] < seam) & (stored["valid"] >= seam)).sum()
        ),
    }
    seam_rows["exact"] = bool(
        seam_rows["straddling_rows_in_rebuilt"] == SEAM_ROWS[site]
        and seam_rows["unmatched_rows_that_straddle"] == SEAM_ROWS[site]
        and seam_rows["unmatched_rows_that_do_not_straddle"] == 0
        and seam_rows["straddling_rows_with_a_stored_twin"] == 0
        and seam_rows["stored_rows_that_straddle"] == 0
    )
    return {
        "site": site,
        "seam_2025_07_01": seam_rows,
        "stored_rows": len(stored["y"]),
        "rebuilt_rows_from_cut_over": len(new_keys),
        "matched": len(new_rows),
        "stored_rows_without_twin": len(old_keys) - len(np.unique(old_rows)),
        "rebuilt_rows_without_twin": len(new_keys) - len(new_rows),
        "values_beyond_tolerance": beyond,
        "worst_difference_relative_to_column_scale": worst_relative,
        "rebuilt_first_origin": str(np.datetime64(int(rebuilt["origin"].min()), "us")),
        "rebuilt_last_origin": str(np.datetime64(int(rebuilt["origin"].max()), "us")),
    }


def join_matrix(*, site: str, rebuilt: dict, stored: dict) -> dict[str, np.ndarray]:
    """Return the rebuilt rows before `STORED_FROM` followed by experiment 633's rows unchanged.

    Args:
        site: The site name, `D1` or `D6`.
        rebuilt: The rebuilt rows' arrays.
        stored: Experiment 633's stored rows' arrays.

    Returns:
        The joined rows' arrays, in origin order.

    Raises:
        ValueError: If the rows are not in origin order, a key repeats, or the two parts overlap.
    """
    cut = int(STORED_FROM.timestamp() * 1_000_000)
    before = rebuilt["origin"] < cut
    if stored["origin"].min() < cut:
        msg = f"{site}: experiment 633's rows start before {STORED_FROM:%Y-%m-%d}"
        raise ValueError(msg)
    joined = {key: np.concatenate([rebuilt[key][before], stored[key]]) for key in rebuilt}
    if (np.diff(joined["origin"]) < 0).any():
        msg = f"{site}: joined rows are not in origin order"
        raise ValueError(msg)
    keys = nodes633.row_key(joined)
    if len(np.unique(keys)) != len(keys):
        msg = f"{site}: joined rows hold a duplicate (origin, lead) key"
        raise ValueError(msg)
    return joined


def cmd_rows(*, args: argparse.Namespace) -> int:
    """Write the training matrices of D1 and D6: rebuilt rows before 2024-04-01, then 633's rows.

    The rows from 2024-04-01 are experiment 633's stored rows, copied unchanged, so that every fit
    of experiment 751 that reads them sees the rows that arm R3 saw. The rebuilt rows from that
    date are compared with the stored rows as a known-answer check. The exit status is 4 if a
    stored row has no rebuilt twin, if the rebuilt rows without a stored twin differ from the rows
    that straddle `SEAM` (origin before 2025-07-01, valid time from it) in any row or count, or if a
    value differs by more than the tolerance. The straddling rows are not copied into the matrix:
    arm R3 never trained on them.
    """
    require_complete_summaries()
    install_rows_patches()
    target_dir = RAW_DIR / "summary"
    target_dir.mkdir(parents=True, exist_ok=True)
    reports, status = [], 0
    for site in SITES:
        target = target_dir / f"{site}.npz"
        if target.exists():
            print(f"{site}: {target} exists, skipped", flush=True)
            continue
        rebuilt = nodes633.build_site(site=site)["new"]  # ty: ignore[invalid-argument-type]
        if (np.diff(rebuilt["origin"]) < 0).any():
            msg = f"{site}: rebuilt rows are not in origin order"
            raise ValueError(msg)
        with np.load(K633_RAW_DIR / f"{site}.npz") as handle:
            stored = {key: handle[key] for key in rebuilt}
        report = overlap_report(site=site, rebuilt=rebuilt, stored=stored)  # ty: ignore[invalid-argument-type]
        reports.append(report)
        print(json.dumps(report), flush=True)
        if (
            report["stored_rows_without_twin"]
            or not report["seam_2025_07_01"]["exact"]
            or report["values_beyond_tolerance"]
        ):
            status = CHECK_FAILED_EXIT
            print(f"{site}: known-answer check FAILED; no matrix written", flush=True)
            continue
        joined = join_matrix(site=site, rebuilt=rebuilt, stored=stored)  # ty: ignore[invalid-argument-type]
        print(f"{site}: {len(joined['y']):,} rows written", flush=True)
        partial = target.with_name(target.name + ".partial")
        with partial.open("wb") as handle:
            np.savez(handle, **joined)  # ty: ignore[invalid-argument-type]
        partial.replace(target)
    if reports:
        (INPUTS / "rows_overlap_check.json").write_text(json.dumps(reports, indent=2) + "\n")
    return status


# --- 4. trailing --------------------------------------------------------------------------------


def install_trailing_patches() -> None:
    """Point experiment 633's table builder at this experiment's summaries and output folder."""
    # e00633_tables.py:38-39: `setup` sets `NODE_SUMMARY_DIR` and `prep.SUMMARY_DIR` to
    # `k.ROOT/inputs/ens_summary_nodes`, where `k` is `e00633_common`; patching `ROOT` moves both.
    k633.ROOT = ROOT
    # e00633_tables.py:26: `OUT` is read by `setup` (:44, `f437.TRAILING_DIR = OUT`) and `build`
    # (:49, :52 through `f437.table_path`).
    tables633.OUT = TRAILING_DIR
    # e00622_b1.py:24: `install_for_build` (:36) filters the series table to `SITES`, and
    # `e00633_tables.build` iterates `prep.primaries()`, which `install_for_build` replaces.
    b1.SITES = SITES


def column_differences(
    *, joined: pl.DataFrame, columns: list[str]
) -> list[tuple[str, int, int, float]]:
    """Return `(column, rows not equal, rows beyond TRAILING_RTOL, worst relative difference)`.

    Two missing values are equal; a missing value against a present one counts as beyond the
    tolerance. The result lists only the columns with a row that is not exactly equal.
    """
    out = []
    for column in columns:
        a = joined[column].cast(pl.Float64).to_numpy()
        b = joined[f"{column}_n"].cast(pl.Float64).to_numpy()
        same = (a == b) | (np.isnan(a) & np.isnan(b))
        if same.all():
            continue
        with np.errstate(invalid="ignore"):
            relative = np.abs(a - b) / np.maximum(np.abs(a), np.abs(b))
        beyond = ~same & ~(relative <= TRAILING_RTOL)
        worst = (
            float(np.nanmax(relative[~same])) if np.isfinite(relative[~same]).any() else BIG_DIFF
        )
        out.append((column, int((~same).sum()), int(beyond.sum()), worst))
    return out


def trailing_differences() -> int:
    """Compare the rebuilt tables with experiment 633's; return 4 if a gated row has no equal twin.

    The gate covers every row of experiment 633's tables with origin from `TRAILING_GATE_FROM`
    (after the thermal-lag history fills) and the columns in `INPUT_COLUMNS`: each must have a twin
    on `(origin_us, valid_us)` that is exactly equal, or equal within `TRAILING_RTOL` relative. The
    rows before that origin are only reported.
    """
    gate_from = int(TRAILING_GATE_FROM.timestamp() * 1_000_000)
    after = int((MISSING_RUN + timedelta(days=1)).timestamp() * 1_000_000)
    status = 0
    for site in SITES:
        mine = pl.read_parquet(TRAILING_DIR / f"{site}.parquet")
        stored = pl.read_parquet(K633_TRAILING_DIR / f"{site}.parquet")
        joined = stored.join(
            mine, on=["origin_us", "valid_us"], suffix="_n", how="inner", validate="1:1"
        )
        print(f"{site}: rebuilt rows {mine.height}, first origin {mine['origin_us'].min()}")
        for label, part in (
            ("before the gate (informational)", joined.filter(pl.col("origin_us") < gate_from)),
            ("gated", joined.filter(pl.col("origin_us") >= gate_from)),
        ):
            stored_rows = stored.filter(
                pl.col("origin_us") < gate_from
                if label.startswith("before")
                else pl.col("origin_us") >= gate_from
            ).height
            print(f"  {label}: 633 rows {stored_rows}, found in the rebuilt table: {part.height}")
            differing = column_differences(joined=part, columns=list(f437.INPUT_COLUMNS))
            for column, count, beyond, worst in differing:
                print(
                    f"    {column:28s} {count:7d} rows not exactly equal, {beyond} beyond "
                    f"{TRAILING_RTOL:g} relative, worst relative {worst:.3g}"
                )
            if not differing:
                print("    every input column exactly equal")
            if label == "gated" and (stored_rows != part.height or any(d[2] for d in differing)):
                print(f"  {site}: GATE FAILED")
                status = CHECK_FAILED_EXIT
        flagged = (
            mine.filter(pl.col("diag_missing_history") > 0, pl.col("origin_us") >= after)
            .with_columns(day=pl.from_epoch("origin_us", time_unit="us").dt.date())
            .group_by("day")
            .agg(rows=pl.len())
            .sort("day")
        )
        print(f"  diag_missing_history rows with origin after {MISSING_RUN:%Y-%m-%d}:")
        print(flagged if flagged.height else "    none")
        early = mine.filter(pl.col("diag_missing_history") > 0, pl.col("origin_us") < after)
        print(f"  diag_missing_history rows up to {MISSING_RUN:%Y-%m-%d}: {early.height}")
    return status


def cmd_trailing(*, args: argparse.Namespace) -> int:
    """Write the thermal-lag and solar-gain tables of D1 and D6 and gate them on 633's tables."""
    require_complete_summaries()
    install_trailing_patches()
    tables633.build()
    for site in SITES:
        table = pl.read_parquet(TRAILING_DIR / f"{site}.parquet")  # fails on a torn file
        if table.is_empty():
            msg = f"{site}: empty table"
            raise ValueError(msg)
    status = trailing_differences()
    print("known-answer check passed" if status == 0 else "known-answer check FAILED")
    return status


# --- 5. flags -----------------------------------------------------------------------------------


def cmd_flags(*, args: argparse.Namespace) -> int:
    """Write the `substation_zero` half-hours of series 27 and 28 and compare them with 398's."""
    if not FLAGGED_KEYS.exists():
        flagged = (
            pl.scan_delta(CLEANED_POWER_DELTA_URI)
            .filter(
                pl.col("drop_reason") == "substation_zero",
                pl.col("time_series_id").is_in(SERIES_IDS),
            )
            .select("time_series_id", pl.col("time").alias("valid_time"), "power", "drop_reason")
            .collect()
            .sort("time_series_id", "valid_time")
        )
        atomic_write_parquet(frame=flagged, target=FLAGGED_KEYS)
    flagged = pl.read_parquet(FLAGGED_KEYS)
    reference = pl.read_parquet(FLAGGED_KEYS_398)
    if flagged.schema != reference.schema:
        print(f"schema differs: mine {flagged.schema}, experiment 398's {reference.schema}")
        return CHECK_FAILED_EXIT
    print(
        f"{flagged.height} flagged half-hours; power values {flagged['power'].unique().to_list()}"
    )
    counts = (
        flagged.group_by("time_series_id", year=pl.col("valid_time").dt.year())
        .agg(n=pl.len())
        .sort("time_series_id", "year")
    )
    print(counts)
    window = pl.col("valid_time").is_between(FLAGGED_COMPARE_FIRST, FLAGGED_COMPARE_LAST)
    mine_keys = flagged.filter(window).select("time_series_id", "valid_time")
    their_keys = reference.filter(window, pl.col("time_series_id").is_in(SERIES_IDS)).select(
        "time_series_id", "valid_time"
    )
    only_mine = mine_keys.join(their_keys, on=["time_series_id", "valid_time"], how="anti").height
    only_theirs = their_keys.join(mine_keys, on=["time_series_id", "valid_time"], how="anti").height
    print(
        f"2024-05-01 to 2026-03-05: mine {mine_keys.height}, experiment 398's {their_keys.height}, "
        f"only mine {only_mine}, only 398's {only_theirs}"
    )
    return CHECK_FAILED_EXIT if only_mine or only_theirs else 0


# --- 6. step-check --------------------------------------------------------------------------------


def monthly_step_table() -> pl.DataFrame:
    """Return the monthly mean, over D1 and D6, of ENS minus ERA5 and of the ENS spread.

    The rows are the matrices in `inputs/raw/summary` with a lead of 12 to 36 hours, and the weather
    is experiment 707's `dense_weather` (ERA5, and CAMS for shortwave) read from the files that
    experiment 633 uses for the same two series.
    """
    # e00633_common.py:46-49 `redirect` sets the grid end and the ERA5 file that carries the two
    # grid supply points; `dense_weather` (e00707_prep.py:758) reads both when it runs.
    common707.GRID_END = k633.GRID_END  # ty: ignore[invalid-assignment]
    common707.ERA5_PATH = k633.E607 / "era5_features.parquet"  # ty: ignore[invalid-assignment]
    names, _, _ = prep707.feature_names()
    mean_cols = [names.index(f"mean_{w}") for w in common707.WEATHER]
    std_cols = [names.index(f"std_{w}") for w in common707.WEATHER]
    series = common707.series_table().filter(pl.col("site").is_in(SITES))
    grid_start = int(common707.GRID_START.timestamp() * 1_000_000)
    precipitation = common707.WEATHER.index("precipitation")
    pieces = []
    for row in series.iter_rows(named=True):
        with np.load(RAW_DIR / "summary" / f"{row['site']}.npz") as handle:
            z = {key: handle[key] for key in ("x", "valid", "lead")}
        keep = (z["lead"] >= prep707.STEP_LEADS_HOURS[0]) & (
            z["lead"] <= prep707.STEP_LEADS_HOURS[1]
        )
        index = ((z["valid"][keep] - grid_start) // 1_800_000_000).astype(np.int64)
        era = prep707.dense_weather(series_id=row["time_series_id"], site=row["site"])[index]
        era[:, precipitation] = np.log1p(np.clip(era[:, precipitation], 0, None))
        x = z["x"][keep]
        month = z["valid"][keep].astype("datetime64[us]").astype("datetime64[M]").astype(str)
        frame = pl.DataFrame({"month": month, "site": np.full(len(month), row["site"])})
        for c, w in enumerate(common707.WEATHER):
            frame = frame.with_columns(
                pl.Series(f"diff_{w}", x[:, mean_cols[c]] - era[:, c]),
                pl.Series(f"spread_{w}", x[:, std_cols[c]]),
            )
        pieces.append(frame.group_by("month", "site").mean())
    return pl.concat(pieces).drop("site").group_by("month").mean().sort("month")


def cmd_step_check(*, args: argparse.Namespace) -> int:
    """Rerun experiment 707's ENS step check on the matrices of D1 and D6.

    For each date in experiment 707's `STEP_DATES` (2023-06-27 and 2024-04-01), each variable, and
    each of ENS minus ERA5 and ENS spread, the step is the absolute difference between the mean of
    the 12 monthly values after the date's month and the 12 before it, in units of the mean of the
    two sides' standard deviations. The exit status is 4 if a step exceeds `STEP_SD_LIMIT`
    standard deviations.
    """
    monthly = monthly_step_table()
    months = monthly["month"].to_list()
    failed = False
    for date in prep707.STEP_DATES:
        label = f"{date:%Y-%m}"
        if label not in months:
            print(f"step at {date:%Y-%m-%d}: no ENS rows in {label}; not checked")
            failed = True
            continue
        at = months.index(label)
        for prefix in ("diff", "spread"):
            for w in common707.WEATHER:
                values = monthly[f"{prefix}_{w}"].to_numpy()
                before, after = values[max(0, at - 12) : at], values[at + 1 : at + 13]
                if len(before) < 3 or len(after) < 3:
                    print(f"{date:%Y-%m-%d} {prefix}_{w}: too few monthly values on one side")
                    failed = True
                    continue
                scale = 0.5 * (before.std(ddof=1) + after.std(ddof=1))
                step = abs(float(after.mean() - before.mean()))
                flag = "FAIL" if step > prep707.STEP_SD_LIMIT * scale else "ok"
                failed |= flag == "FAIL"
                print(
                    f"{date:%Y-%m-%d} {prefix}_{w}: step {step:.4g}, scale {scale:.4g}, "
                    f"{step / max(scale, 1e-12):.1f} sd: {flag}"
                )
    print("STEP CHECK FAILED" if failed else "step check passed")
    return CHECK_FAILED_EXIT if failed else 0


# --- command line -------------------------------------------------------------------------------


def parse_args(*, argv: list[str]) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("summaries", "check-summaries"):
        p = sub.add_parser(name)
        p.add_argument("--workers", type=int, default=2)
        p.add_argument("--limit", type=int, default=None, help="build only the first N runs")
        p.add_argument("--out", default=None, help="a folder to write into instead of the default")
        if name == "summaries":
            p.add_argument("--no-links", action="store_true", help="do not link 633's files")
    for name in ("rows", "trailing", "flags", "step-check"):
        sub.add_parser(name)
    return parser.parse_args(argv)


def main(*, argv: list[str]) -> int:
    """Run one command and return its exit status."""
    args = parse_args(argv=argv)
    handlers = {
        "summaries": cmd_summaries,
        "check-summaries": cmd_check_summaries,
        "rows": cmd_rows,
        "trailing": cmd_trailing,
        "flags": cmd_flags,
        "step-check": cmd_step_check,
    }
    return handlers[args.command](args=args)


if __name__ == "__main__":
    sys.exit(main(argv=sys.argv[1:]))
