# ruff: noqa: E402
r"""Build the ENS input tables of the December 2026 runs for experiment 812, from the local table.

A thin wrapper around experiment 792's unedited `build_farm`, as experiment 808's
`e00808_ens_extras.py` did for November. The wrapper moves the sun grid of experiment 792 to the
last run plus 16 days, so the half-hours up to 348 hours after the last run are on the grid, and it
runs the builder with `out_dir` under `e00812_common.DECEMBER_DIR`. No download is made: the local
ECMWF ENS table holds all 51 members of every run to 2026-12-14.

- **Overlap gate.** The runs of 2026-11-28 to 2026-11-30 are rebuilt into `overlap_gate/` and must
  equal the rows of experiment 808's `ens_extended` tables. Every input column and the keys are
  compared (the largest absolute difference must be at most `OVERLAP_TOLERANCE`). The `actual`
  column is excluded from the gate, because experiment 808 built its rows before the power of
  2026-11-28 onward was observed; its agreement where both hold a value is printed instead.
- **December tables.** The runs from 2026-12-01 to the last run whose first valid half-hour (12
  hours after the run) is no later than the latest observed power of any farm, one table per farm
  in `DECEMBER_DIR/<farm>.parquet`. The builder refuses to overwrite an existing table built by
  other code or options.

Each farm's build appends a line to `time_log.csv`; a failure writes a record to the failure
folder and exits with code 3.

    PYTHONPATH=<folders of experiments 666, 742, 743, 745, 792, and 808> OMP_NUM_THREADS=1 \
        taskset -c 20-23 .venv/bin/python ml-experiments/00812-*/e00812_december_inputs.py \
        [--sites A] [--init-to 2026-12-13] [--overlap-only]
"""

import argparse
import csv
import json
import os
import sys
import time
import traceback
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00745_common as p745
import e00792_common as p792
import e00792_inputs as builder
import e00812_common as paths
import polars as pl
from studies.power import scan_power
from studies.pv_dataset import pv_sites

REQUIRED: Final[dict[ModuleType, Iterable[str]]] = {
    common: ("SOLAR_DAYS",),
    p745: ("claim", "code_stamp", "write_stamp", "require_attributes"),
    p792: ("GRID_END", "BASE", "EXTRAS", "FIRST_INIT", "LAST_INIT"),
    builder: ("build_farm", "sun_grid", "day_rows"),
    paths: (
        "DECEMBER_DIR",
        "EXPERIMENT_DIRS",
        "FAILURE_DIR",
        "FAILURE_EXIT_CODE",
        "REFIT",
        "TIME_LOG_PATH",
        "safe_output",
    ),
}
"""The attributes this script takes from each imported module, checked at import and in tests."""
p745.require_attributes(required=REQUIRED)

OVERLAP_FROM: Final[datetime] = datetime(2026, 11, 28, tzinfo=UTC)
OVERLAP_TO: Final[datetime] = datetime(2026, 11, 30, tzinfo=UTC)
FIRST_LEAD_HOURS: Final[int] = 12
"""The first half-hour of a run is this many hours after the run (experiment 745's first lead)."""
GRID_MARGIN_DAYS: Final[int] = 16
"""The sun grid must reach 348 hours after the last run."""
OVERLAP_TOLERANCE: Final[float] = 0.0
"""The rebuilt runs must equal experiment 808's rows exactly."""
DAY_BANDS: Final[int] = len(common.SOLAR_DAYS)
KEYS: Final[tuple[str, ...]] = ("init_time", "time")
INPUT_COLUMNS: Final[tuple[str, ...]] = (*p792.BASE, *p792.EXTRAS)
"""The columns of the overlap gate: every input of experiment 792, not `actual`."""
ENS_EXTENDED_DIR: Final[Path] = paths.EXPERIMENT_DIRS[808] / "ens_extended"
OVERLAP_DIR: Final[Path] = paths.DECEMBER_DIR / "overlap_gate"
LOG_COLUMNS: Final[tuple[str, ...]] = ("job", "device", "start_utc", "end_utc", "seconds", "status")


def log_time(
    *,
    job: str,
    start: float,
    end: float,
    status: str = "ok",
    path: Path = paths.TIME_LOG_PATH,
) -> None:
    """Append one line to the time log: job, device, start and end in UTC, seconds, status.

    Args:
        job: The job name.
        start: The start, in seconds since the epoch.
        end: The end, in seconds since the epoch.
        status: `ok` or `failed`.
        path: The time log, which must lie inside this experiment's data folder.
    """
    path = paths.safe_output(path=path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(LOG_COLUMNS)
        writer.writerow(
            [
                job,
                "CPU",
                datetime.fromtimestamp(start, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                datetime.fromtimestamp(end, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                f"{end - start:.1f}",
                status,
            ]
        )


def write_failure_record(
    *, error: BaseException, script: str, folder: Path = paths.FAILURE_DIR
) -> Path:
    """Write a failure record with the exception message and traceback; return its path.

    Args:
        error: The exception.
        script: The name of the failing script.
        folder: The failure folder, which must lie inside this experiment's data folder.

    Returns:
        The path of the JSON record.
    """
    folder = paths.safe_output(path=folder)
    folder.mkdir(parents=True, exist_ok=True)
    now = datetime.now(tz=UTC)
    record = {
        "script": script,
        "argv": sys.argv,
        "time": f"{now}",
        "exception": repr(error),
        "message": str(error),
        "traceback": "".join(traceback.format_exception(error)),
    }
    path = folder / f"{Path(script).stem}_{now:%Y%m%dT%H%M%S%f}.json"
    path.write_text(json.dumps(record, indent=2))
    return path


def guarded_main(*, main: Callable[[], None]) -> None:
    """Run `main`; on an exception write a failure record and exit with `FAILURE_EXIT_CODE`.

    Args:
        main: The entry point.
    """
    try:
        main()
    except SystemExit:
        raise
    except BaseException as error:  # noqa: BLE001 - every failure gets a record
        record = write_failure_record(error=error, script=Path(sys.argv[0]).name)
        print(f"FAILED: {error!r}; record in {record}", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.exit(paths.FAILURE_EXIT_CODE)


def write_json(*, payload: dict[str, Any], path: Path) -> None:
    """Write a JSON file atomically inside this experiment's data folder."""
    path = paths.safe_output(path=path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.rename(path)


def extend_sun_grid(*, end: datetime) -> None:
    """Move experiment 792's sun grid end, which its `sun_grid` reads when it is called.

    The module attribute is set through the module dictionary, as experiment 808 did for
    November, so the builder file stays unedited.

    Args:
        end: The new exclusive end of the sun grid.

    Raises:
        AssertionError: If the module attribute did not change.
    """
    vars(p792)["GRID_END"] = end
    if end != p792.GRID_END:
        msg = "the sun grid end of experiment 792 did not move"
        raise AssertionError(msg)


def last_run_with_observed_first_day(*, last_observed: datetime) -> datetime:
    """Return the last 00 UTC run whose first valid half-hour has observed power.

    Args:
        last_observed: The latest half-hour with observed power.

    Returns:
        The 00 UTC run whose first valid half-hour (`FIRST_LEAD_HOURS` after it) is no later than
        `last_observed`.
    """
    latest = last_observed - timedelta(hours=FIRST_LEAD_HOURS)
    return latest.replace(hour=0, minute=0, second=0, microsecond=0)


def latest_observed_power(*, time_series_ids: Sequence[int]) -> datetime:
    """Return the latest half-hour with observed (non-null) power of any of the series.

    Args:
        time_series_ids: The farms' time series identifiers.

    Returns:
        The latest observed half-hour, in UTC.

    Raises:
        ValueError: If no power is observed.
    """
    latest = (
        scan_power()
        .filter(
            pl.col("time_series_id").is_in(list(time_series_ids)) & pl.col("power").is_not_null()
        )
        .select(pl.col("time").max())
        .collect()
        .item()
    )
    if latest is None:
        msg = "no observed power for the farms"
        raise ValueError(msg)
    return latest if latest.tzinfo else latest.replace(tzinfo=UTC)


def compare_overlap(*, rebuilt: pl.DataFrame, stored: pl.DataFrame) -> dict[str, Any]:
    """Compare rebuilt rows of the overlap runs with experiment 808's rows.

    The keys and every column of `INPUT_COLUMNS` are compared; a null or NaN on both sides counts
    as equal. The `actual` column is summarised separately.

    Args:
        rebuilt: The rebuilt rows of one farm.
        stored: Experiment 808's rows of the same runs.

    Returns:
        The row counts, the number of matched rows, the largest absolute difference over the input
        columns and the column that holds it, and the summary of `actual`.

    Raises:
        ValueError: If a table repeats a key or a column is missing.
    """
    for table in (rebuilt, stored):
        if table.select(pl.struct(*KEYS).is_duplicated().any()).item():
            msg = "an overlap table repeats a key"
            raise ValueError(msg)
    joined = stored.join(rebuilt, on=list(KEYS), how="inner", suffix="_rebuilt", validate="1:1")
    worst = 0.0
    worst_column = ""
    for column in INPUT_COLUMNS:
        left = joined[column].cast(pl.Float64).fill_null(float("nan"))
        right = joined[f"{column}_rebuilt"].cast(pl.Float64).fill_null(float("nan"))
        both_nan = left.is_nan() & right.is_nan()
        if (left.is_nan() ^ right.is_nan()).any():
            gap = float("inf")
        else:
            gap = float(
                pl.select(pl.when(both_nan).then(0.0).otherwise((left - right).abs()).max()).item()
                or 0.0
            )
        if gap > worst:
            worst, worst_column = gap, column
    both = joined.filter(
        pl.col("actual").is_not_null()
        & pl.col("actual_rebuilt").is_not_null()
        & pl.col("actual").is_not_nan()
        & pl.col("actual_rebuilt").is_not_nan()
    )
    actual_gap = (
        both.select((pl.col("actual") - pl.col("actual_rebuilt")).abs().max()).item()
        if both.height
        else 0.0
    )
    return {
        "stored_rows": stored.height,
        "rebuilt_rows": rebuilt.height,
        "matched_rows": joined.height,
        "max_abs_difference": worst,
        "worst_column": worst_column,
        "actual_rows_compared": both.height,
        "actual_max_abs_difference": actual_gap,
        "actual_newly_observed_rows": joined.filter(
            pl.col("actual").is_null() & pl.col("actual_rebuilt").is_not_null()
        ).height,
        "passed": bool(
            joined.height == stored.height == rebuilt.height and worst <= OVERLAP_TOLERANCE
        ),
    }


def validate_december(*, table: pl.DataFrame, last_init: datetime, site: str) -> dict[str, Any]:
    """Check one farm's December table: every run present, all day bands, no repeated key.

    Args:
        table: The farm's December input table.
        last_init: The last run that must be present.
        site: The farm label, for messages.

    Returns:
        The summary: rows, runs, first and last run, and the number of day bands per run.

    Raises:
        ValueError: If a run is missing or outside the range, a run lacks day bands, or a key
            repeats.
    """
    first = paths.REFIT
    expected = (last_init - first).days + 1
    runs = (
        table.group_by("init_time").agg(pl.col("day").n_unique().alias("bands")).sort("init_time")
    )
    if table.select(pl.struct(*KEYS).is_duplicated().any()).item():
        msg = f"farm {site}: a (init_time, time) key repeats"
        raise ValueError(msg)
    if runs["init_time"].min() != first or runs["init_time"].max() != last_init:
        msg = f"farm {site}: runs {runs['init_time'].min()} to {runs['init_time'].max()}"
        raise ValueError(msg)
    if runs.height != expected:
        msg = f"farm {site}: {runs.height} runs, expected {expected} from {first} to {last_init}"
        raise ValueError(msg)
    short = runs.filter(pl.col("bands") != DAY_BANDS)
    if short.height:
        msg = f"farm {site}: runs without all {DAY_BANDS} day bands: {short.rows()}"
        raise ValueError(msg)
    return {
        "rows": table.height,
        "runs": runs.height,
        "first_run": f"{first:%Y-%m-%d}",
        "last_run": f"{last_init:%Y-%m-%d}",
        "last_valid_time": f"{table['time'].max()}",
    }


def run_overlap_gate(*, names: Sequence[str]) -> dict[str, Any]:
    """Rebuild the runs of 2026-11-28 to 2026-11-30 and require equality with experiment 808.

    Args:
        names: The farms to rebuild.

    Returns:
        The per-farm comparison records.

    Raises:
        RuntimeError: If a farm differs.
    """
    out_dir = paths.safe_output(path=OVERLAP_DIR)
    records: dict[str, Any] = {}
    for site in names:
        started = time.time()
        builder.build_farm(site=site, init_from=OVERLAP_FROM, init_to=OVERLAP_TO, out_dir=out_dir)
        log_time(job=f"december inputs overlap {site}", start=started, end=time.time())
        rebuilt = pl.read_parquet(out_dir / f"{site}.parquet")
        stored = pl.read_parquet(ENS_EXTENDED_DIR / f"{site}.parquet").filter(
            (pl.col("init_time") >= OVERLAP_FROM) & (pl.col("init_time") <= OVERLAP_TO)
        )
        records[site] = compare_overlap(rebuilt=rebuilt, stored=stored)
        print(
            f"overlap gate, farm {site}: {records[site]['matched_rows']} of "
            f"{records[site]['stored_rows']} rows matched, largest absolute difference "
            f"{records[site]['max_abs_difference']:.3g} (limit {OVERLAP_TOLERANCE}, column "
            f"{records[site]['worst_column'] or '-'}); `actual` differs by "
            f"{records[site]['actual_max_abs_difference']:.3g} on "
            f"{records[site]['actual_rows_compared']} rows, "
            f"{records[site]['actual_newly_observed_rows']} rows newly observed",
            flush=True,
        )
    passed = all(r["passed"] for r in records.values())
    write_json(
        payload={"tolerance": OVERLAP_TOLERANCE, "farms": records, "passed": passed},
        path=paths.DECEMBER_DIR / "overlap_gate.json",
    )
    if not passed:
        msg = f"the overlap gate failed: {[s for s, r in records.items() if not r['passed']]}"
        raise RuntimeError(msg)
    return records


def parse_args(*, argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Return the command-line options."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites", nargs="+", default=None, help="Farms (a smoke test passes one).")
    parser.add_argument("--init-to", type=str, default=None, help="Last run built, inclusive.")
    parser.add_argument("--overlap-only", action="store_true", help="Run only the overlap gate.")
    return parser.parse_args(argv)


def main() -> None:
    """Run the overlap gate, then build the December tables."""
    args = parse_args()
    sites = pv_sites()
    if args.sites is not None:
        sites = sites.filter(pl.col("site").is_in(args.sites))
    names = sites["site"].to_list()
    last_observed = latest_observed_power(time_series_ids=sites["time_series_id"].to_list())
    last_init = (
        datetime.fromisoformat(args.init_to).replace(tzinfo=UTC)
        if args.init_to
        else last_run_with_observed_first_day(last_observed=last_observed)
    )
    print(f"latest observed power {last_observed}; last run built {last_init:%Y-%m-%d}", flush=True)
    extend_sun_grid(end=last_init + timedelta(days=GRID_MARGIN_DAYS))
    run_overlap_gate(names=names)
    if args.overlap_only:
        return
    out_dir = paths.safe_output(path=paths.DECEMBER_DIR)
    summary: dict[str, Any] = {
        "latest_observed_power": f"{last_observed}",
        "last_run": f"{last_init:%Y-%m-%d}",
        "farms": {},
    }
    for site in names:
        started = time.time()
        try:
            builder.build_farm(site=site, init_from=paths.REFIT, init_to=last_init, out_dir=out_dir)
        except BaseException:
            log_time(job=f"december inputs {site}", start=started, end=time.time(), status="failed")
            raise
        log_time(job=f"december inputs {site}", start=started, end=time.time())
        summary["farms"][site] = validate_december(
            table=pl.read_parquet(out_dir / f"{site}.parquet"), last_init=last_init, site=site
        )
        print(f"farm {site}: {summary['farms'][site]}", flush=True)
    write_json(payload=summary, path=paths.DECEMBER_DIR / "december_inputs_summary.json")


if __name__ == "__main__":
    guarded_main(main=main)
