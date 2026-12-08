"""Experiment 760: extend the inputs of the two grid supply points to 2026-12-04 (CPU).

Every command writes only under this experiment's `inputs/` and `checks/` (`E760_ROOT` redirects
both for a smoke run) and never edits another experiment's files. Every command is idempotent and
resumable: an output that exists is skipped, and every file is written under a `.partial` name and
then renamed. The commands run in this order:

1. `observed`: experiment 740's arm R power grid, plus the cleaned power table's readings of series
   27 and 28 after 2026-11-06 14:00 UTC, **not negated** (the table carries series 28's corrected
   sign). Gates: every shared half-hour equals experiment 740's grid within 1e-4 MW, series 28 is
   never the negative, the old rows' lag columns are unchanged, and series 28's November 2026 mean
   is positive.
2. `flags`: the `substation_zero` half-hours of series 27 and 28 (882 and 10 in all; 855 and 1 from
   2024-01-01; 856 and 2 from 2022-11-01; none after 2025-09).
3. `check-summaries`: rebuilds the 31 ENS runs of October 2026 and compares them with experiment
   633's stored summaries (exit 4 above 1e-4).
4. `summaries`: links experiment 751's summaries and builds the runs of 2026-11-01 to 2026-12-04;
   every file's origins are checked to be that day at 09:00 UTC, so no weather postdates its origin.
5. `cams`: hourly CAMS irradiance at D1 and D6 to 2026-12-01, with November 2026 as the mean of the
   15-minute values; gated on the overlap with the hourly file.
6. `trailing`: the thermal-lag and solar-gain tables to 2026-12-19, gated on experiment 751's
   tables and on finite bundles T and S for the new runs. The two previous-day CAMS columns of the
   ship origins 2026-12-02 to 04 stay NaN (no CAMS after 2026-12-01 00:00), the one exemption.
7. `rows`: the training matrices (experiment 751's rows unchanged, then the new rows).
8. `testrows`: `inputs/raw_test` (origins 2024-11-01 to 2026-11-30) and `inputs/raw_ship`
   (2026-12-01 to 2026-12-04), gated on experiment 750's test rows for 2026-05 to 2026-10.
9. `step-check`: experiment 707's ENS step check on the extended matrices (report only).
10. `hashes`: `checks/input_hashes.json`; `compare-hashes` repeats it after the fits.

**Run it with the experiment folders on `PYTHONPATH`** (`source ml-experiments/00524*/env.sh`),
and `POLARS_MAX_THREADS=1` and `OMP_NUM_THREADS=1` on the command line.

Usage: python e00760_data.py COMMAND [--workers N] [--limit N] [--smoke]

Exit codes: see `e00760_common`.
"""

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import e00397_prep as prep397  # ty: ignore[unresolved-import]
import e00428_data as data428  # ty: ignore[unresolved-import]
import e00437_features as f437  # ty: ignore[unresolved-import]
import e00633_common as k633  # ty: ignore[unresolved-import]
import e00633_nodes as nodes633  # ty: ignore[unresolved-import]
import e00633_tables as tables633  # ty: ignore[unresolved-import]
import e00740_common as k740  # ty: ignore[unresolved-import]
import e00751_inputs as in751  # ty: ignore[unresolved-import]
import e00760_common as mine
import numpy as np
import polars as pl
from studies.power import CLEANED_POWER_DELTA_URI, scan_power
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SERIES_IDS: Final[tuple[int, int]] = (k740.SERIES_27, k740.SERIES_28)
POWER_COLUMNS: Final[tuple[str, ...]] = (
    "power", "power_lag_24h", "power_lag_48h", "power_lag_168h", "power_lag_336h",
)  # fmt: skip
LAG_HOURS: Final[dict[str, int]] = {
    "power_lag_24h": 24, "power_lag_48h": 48, "power_lag_168h": 168, "power_lag_336h": 336,
}  # fmt: skip
OBSERVED_TOLERANCE: Final[float] = 1e-4
FLAG_COUNTS: Final[dict[int, int]] = {k740.SERIES_28: 882, k740.SERIES_27: 10}
"""All `substation_zero` flags of the cleaned power table (the gate)."""
FLAG_SUBSETS: Final[dict[str, tuple[datetime, dict[int, int]]]] = {
    "from_2024_01_01": (datetime(2024, 1, 1, tzinfo=UTC), {k740.SERIES_28: 855, k740.SERIES_27: 1}),
    "from_2022_11_01": (
        datetime(2022, 11, 1, tzinfo=UTC),
        {k740.SERIES_28: 856, k740.SERIES_27: 2},
    ),
}
"""Flags inside later windows, printed beside the total (report only)."""
LAST_FLAG: Final[datetime] = datetime(2025, 9, 30, 23, 30, tzinfo=UTC)
CHECK_RUNS_FIRST: Final[datetime] = datetime(2026, 10, 1, tzinfo=UTC)
NEW_RUNS_FIRST: Final[datetime] = datetime(2026, 11, 1, tzinfo=UTC)
LAST_RUN: Final[datetime] = datetime(2026, 12, 4, tzinfo=UTC)
ROWS_FIRST_RUN: Final[datetime] = datetime(2026, 10, 17, tzinfo=UTC)
"""The first run whose rows are rebuilt: experiment 751's rows hold origins to 2026-10-31."""
E751_LAST_RUN: Final[datetime] = datetime(2026, 10, 31, tzinfo=UTC)
CAMS_HOURLY_END: Final[datetime] = datetime(2026, 11, 1, tzinfo=UTC)
CAMS_OVERLAP_FIRST: Final[datetime] = datetime(2026, 7, 1, 1, tzinfo=UTC)
CAMS_MAE_LIMIT: Final[float] = 0.01
CAMS_MAX_LIMIT: Final[float] = 0.5
CAMS_SHIFT_MIN_MAE: Final[float] = 10.0
GATE_ORIGINS_FIRST: Final[datetime] = datetime(2026, 5, 1, tzinfo=UTC)
GATE_ORIGINS_LAST: Final[datetime] = datetime(2026, 10, 31, tzinfo=UTC)
CHECK_FAILED_EXIT: Final[int] = mine.GATE_FAILED_EXIT


def inputs() -> Path:
    """Return the inputs folder under the run's root."""
    return mine.experiment_root() / "inputs"


def checks_dir() -> Path:
    """Return the checks folder under the run's root."""
    return mine.experiment_root() / "checks"


def write_json(*, body: Any, target: Path) -> None:
    """Write a JSON file atomically."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    partial.write_text(json.dumps(body, indent=1, default=str))
    partial.replace(target)


def run_dates(*, first: datetime, last: datetime) -> list[datetime]:
    """Return every 00:00 UTC run from `first` to `last`, inclusive."""
    return [first + timedelta(days=i) for i in range((last - first).days + 1)]


def check(*, ok: bool, message: str) -> None:
    """Raise `GateFailedError` (exit 4) with `message` unless `ok`."""
    if not ok:
        raise mine.GateFailedError(message)


# --- 1. observed --------------------------------------------------------------------------------


def lag_columns(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Return `frame` with each lag column recomputed as the power at `valid_time - h`."""
    base = frame.select("time_series_id", "valid_time", "power").rename({"power": "_lagged"})
    out = frame.drop(*LAG_HOURS)
    for name, hours in LAG_HOURS.items():
        shifted = base.select(
            "time_series_id",
            (pl.col("valid_time") + pl.duration(hours=hours)).alias("valid_time"),
            pl.col("_lagged").alias(name),
        )
        out = out.join(shifted, on=["time_series_id", "valid_time"], how="left", validate="1:1")
    return out.select(frame.columns)


def extend_observed(*, old: pl.DataFrame, delta: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Return the extended grid and a report; raise `GateFailedError` if a gate fails.

    Args:
        old: Experiment 740's grid (all series, series 28 negated).
        delta: The cleaned power table's readings of series 27 and 28 (`time_series_id`,
            `valid_time`, `power`).

    Returns:
        The grid with the delta's rows after `OBSERVED_MERGE_AT` appended, unnegated, and the
        report of the checks.
    """
    keys = ["time_series_id", "valid_time"]
    old_two = old.filter(pl.col("time_series_id").is_in(SERIES_IDS))
    shared = old_two.join(delta, on=keys, how="inner", suffix="_delta")
    difference = (pl.col("power") - pl.col("power_delta")).abs()
    sums = shared.select(
        max_difference=difference.max(),
        n_negated=(
            (pl.col("time_series_id") == k740.SERIES_28)
            & ((pl.col("power") + pl.col("power_delta")).abs() < OBSERVED_TOLERANCE)
            & (pl.col("power_delta").abs() > 10 * OBSERVED_TOLERANCE)
        ).sum(),
    ).row(0, named=True)
    check(
        ok=shared.height > 0 and sums["max_difference"] <= OBSERVED_TOLERANCE,
        message=f"the cleaned table differs from experiment 740's grid by {sums['max_difference']}",
    )
    check(ok=sums["n_negated"] == 0, message="series 28 of the cleaned table is negated")
    new = delta.filter(pl.col("valid_time") > mine.OBSERVED_MERGE_AT).with_columns(
        *[pl.lit(None, dtype=old.schema[c]).alias(c) for c in LAG_HOURS]
    )
    combined = pl.concat([old, new.select(old.columns).cast(old.schema)]).sort(keys)
    recomputed = lag_columns(frame=combined)
    on_old = combined.join(old.select(keys), on=keys, how="semi")
    recomputed_old = recomputed.join(old.select(keys), on=keys, how="semi")
    changed = {}
    for name in LAG_HOURS:
        a = on_old.sort(keys)[name].cast(pl.Float64).to_numpy()
        b = recomputed_old.sort(keys)[name].cast(pl.Float64).to_numpy()
        changed[name] = int((~((a == b) | (np.isnan(a) & np.isnan(b)))).sum())
    check(
        ok=not any(changed.values()),
        message=f"the old rows' lag columns change when recomputed: {changed}",
    )
    # Old rows keep their stored lags; the new rows take the recomputed ones.
    fresh = recomputed.join(old.select(keys), on=keys, how="anti")
    out = pl.concat([old, fresh.cast(old.schema)]).sort(keys)
    november: Any = out.filter(
        pl.col("valid_time") >= datetime(2026, 11, 1, tzinfo=UTC),
        pl.col("time_series_id") == k740.SERIES_28,
    )["power"].mean()
    check(
        ok=november is not None and november > 0,
        message=f"series 28's November 2026 mean is {november}",
    )
    report = {
        "rows_old": old.height, "rows_new": out.height, "appended": out.height - old.height,
        "shared_rows_compared": shared.height, "max_shared_difference": sums["max_difference"],
        "lag_columns_changed_on_old_rows": changed, "series_28_november_mean_mw": november,
        "last_valid": {
            int(s): str(out.filter(pl.col("time_series_id") == s)["valid_time"].max())
            for s in SERIES_IDS
        },
    }  # fmt: skip
    return out, report


def cmd_observed(*, args: argparse.Namespace) -> int:
    """Write `inputs/observed.parquet`: experiment 740's grid extended with the cleaned table."""
    target = inputs() / "observed.parquet"
    if target.exists():
        print(f"{target} exists, skipped", flush=True)
        return 0
    old = pl.read_parquet(mine.E740_OBSERVED)
    delta = (
        scan_power()
        .filter(pl.col("time_series_id").is_in(SERIES_IDS), pl.col("time") <= mine.TRUTH_END)
        .select(
            pl.col("time_series_id").cast(pl.Int32),
            pl.col("time").alias("valid_time"),
            pl.col("power").cast(old.schema["power"]),
        )
        .collect()
    )
    out, report = extend_observed(old=old, delta=delta)
    in751.atomic_write_parquet(frame=out, target=target)
    write_json(body=report, target=checks_dir() / "observed.json")
    print(json.dumps(report, indent=1), flush=True)
    return 0


# --- 2. flags -----------------------------------------------------------------------------------


def cmd_flags(*, args: argparse.Namespace) -> int:
    """Copy experiment 751's flagged keys and assert they equal the table's `substation_zero`."""
    target = inputs() / "flagged_keys.parquet"
    flagged = pl.read_parquet(in751.FLAGGED_KEYS) if in751.FLAGGED_KEYS.exists() else None
    fresh = (
        pl.scan_delta(CLEANED_POWER_DELTA_URI)
        .filter(
            pl.col("drop_reason") == "substation_zero", pl.col("time_series_id").is_in(SERIES_IDS)
        )
        .select(
            pl.col("time_series_id"), pl.col("time").alias("valid_time"), "power", "drop_reason"
        )
        .collect()
        .sort("time_series_id", "valid_time")
    )
    keys = ["time_series_id", "valid_time"]
    counts = {int(s): int((fresh["time_series_id"] == s).sum()) for s in SERIES_IDS}
    check(ok=counts == FLAG_COUNTS, message=f"flag counts {counts} differ from {FLAG_COUNTS}")
    subsets = {
        name: {
            int(s): int(((fresh["time_series_id"] == s) & (fresh["valid_time"] >= start)).sum())
            for s in SERIES_IDS
        }
        for name, (start, _) in FLAG_SUBSETS.items()
    }
    for name, (_, expected) in FLAG_SUBSETS.items():
        print(f"flags {name}: {subsets[name]} (expected {expected})", flush=True)
    last_flag: Any = fresh["valid_time"].max()
    check(
        ok=last_flag <= LAST_FLAG,
        message=f"a substation_zero flag after {LAST_FLAG}: {last_flag}",
    )
    if flagged is not None:
        same = flagged.select(keys).sort(keys).equals(fresh.select(keys).sort(keys))
        check(ok=same, message="experiment 751's flagged keys differ from the cleaned table's")
    if not target.exists():
        in751.atomic_write_parquet(frame=flagged if flagged is not None else fresh, target=target)
    print(f"flags: {counts} {subsets}; none after {LAST_FLAG:%Y-%m}", flush=True)
    return 0


# --- 3 and 4. summaries -------------------------------------------------------------------------


def leakage_problems(*, folder: Path, runs: list[datetime]) -> list[str]:
    """Return the problems of the summary files of `runs`: origins other than the run's 09:00."""
    problems = []
    for run in runs:
        path = in751.run_path(folder=folder, run=run)
        if not path.exists():
            continue
        origins = (
            pl.read_parquet(path, columns=["power_fcst_init_time"])["power_fcst_init_time"]
            .unique()
            .to_list()
        )
        problems += [
            f"{run:%Y-%m-%d}: {p}"
            for p in mine.summary_origin_problems(run_date=run, origins=origins)
        ]
    return problems


def cmd_check_summaries(*, args: argparse.Namespace) -> int:
    """Rebuild the runs of October 2026 and compare them with experiment 633's stored summaries."""
    scratch = inputs() / "check_summaries"
    runs = run_dates(first=CHECK_RUNS_FIRST, last=E751_LAST_RUN)
    if args.limit:
        runs = runs[: args.limit]
    failed = in751.build_runs(runs=runs, out=scratch, workers=args.workers)
    check(ok=not failed, message=f"{len(failed)} rebuilt runs failed their checks: {failed[:3]}")
    worst = dict.fromkeys(in751.SUMMARY_COLUMNS[len(in751.KEY_COLUMNS) :], 0.0)
    for run in runs:
        mine_table = pl.read_parquet(in751.run_path(folder=scratch, run=run))
        stored = pl.read_parquet(in751.run_path(folder=in751.K633_SUMMARY_DIR, run=run))
        for column, value in in751.compare_summaries(mine=mine_table, stored=stored).items():
            worst[column] = max(worst[column], value)
    top = max(worst.values())
    write_json(
        body={"runs": len(runs), "worst_by_column": worst, "tolerance": in751.SUMMARY_TOLERANCE},
        target=checks_dir() / "check_summaries.json",
    )
    print(f"check-summaries: {len(runs)} runs, worst difference {top:.3e}", flush=True)
    check(ok=top <= in751.SUMMARY_TOLERANCE, message=f"known-answer check failed: {top}")
    return 0


def cmd_summaries(*, args: argparse.Namespace) -> int:
    """Link experiment 751's summaries and build the runs of 2026-11-01 to 2026-12-04."""
    out = inputs() / "ens_summary_nodes"
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for source in sorted((in751.SUMMARY_DIR).glob("init=*.parquet")):
        link = out / source.name
        resolved = source.resolve()
        if link.is_symlink():
            check(ok=link.resolve() == resolved, message=f"{link} points at {link.resolve()}")
        elif link.exists():
            check(ok=False, message=f"{link} exists and is not a link")
        else:
            link.symlink_to(resolved)
        count += 1
    print(f"linked {count} of experiment 751's summaries", flush=True)
    held = in751.runs_in_table()
    runs = run_dates(first=NEW_RUNS_FIRST, last=LAST_RUN)
    if args.limit:
        runs = runs[: args.limit]
    present = [r for r in runs if r in held]
    missing = [r for r in runs if r not in held]
    failed = in751.build_runs(runs=present, out=out, workers=min(args.workers, 4))
    problems = leakage_problems(folder=out, runs=present)
    write_json(
        body={
            "missing_from_nwp_table": [f"{r:%Y-%m-%d}" for r in missing],
            "failed_checks": failed, "origin_problems": problems,
        },
        target=inputs() / "summaries_missing.json",
    )  # fmt: skip
    check(ok=not missing, message=f"runs missing from the NWP table: {missing}")
    check(ok=not failed, message=f"{len(failed)} summaries failed their checks")
    check(ok=not problems, message=f"summary origins break the origin-time rule: {problems[:3]}")
    return 0


# --- 5. cams ------------------------------------------------------------------------------------


def hourly_from_fifteen_minutes(*, fifteen: pl.DataFrame) -> pl.DataFrame:
    """Return period-ending hourly means of 15-minute period-ending values (4 per hour).

    The hour ending at `T` is the mean of the quarter-hours ending at `T - 45 min` to `T`.
    Reliability is the minimum of the four.
    """
    hourly = (
        fifteen.with_columns(
            time=(pl.col("time") - pl.duration(minutes=1)).dt.truncate("1h") + pl.duration(hours=1)
        )
        .group_by("site", "time")
        .agg(
            pl.col("ghi_w_m2").mean().cast(pl.Float32),
            pl.col("clear_sky_ghi_w_m2").mean().cast(pl.Float32),
            pl.col("reliability").min().cast(pl.Float32),
            n=pl.len(),
        )
        .sort("site", "time")
    )
    check(ok=bool((hourly["n"] == 4).all()), message="an hour does not hold 4 quarter-hours")
    return hourly.drop("n")


def cams_gate(*, hourly_file: pl.DataFrame, from_fifteen: pl.DataFrame) -> dict[str, float]:
    """Gate the 15-minute hourly means on the hourly file over their overlap; return the figures.

    The mean absolute difference must be under `CAMS_MAE_LIMIT`, the largest under `CAMS_MAX_LIMIT`,
    and a shift of one hour either way must give a mean absolute difference above
    `CAMS_SHIFT_MIN_MAE`.
    """
    keys = ["site", "time"]
    joined = hourly_file.join(from_fifteen, on=keys, how="inner", suffix="_15")
    check(ok=joined.height > 1000, message=f"only {joined.height} overlapping CAMS hours")
    difference = (pl.col("ghi_w_m2") - pl.col("ghi_w_m2_15")).abs()
    figures = joined.select(mae=difference.mean(), maximum=difference.max()).row(0, named=True)
    shifts = {}
    for hours in (-1, 1):
        shifted = from_fifteen.with_columns(time=pl.col("time") + pl.duration(hours=hours))
        both = hourly_file.join(shifted, on=keys, how="inner", suffix="_15")
        difference: Any = (both["ghi_w_m2"] - both["ghi_w_m2_15"]).abs().mean()
        shifts[hours] = float(difference)
    check(ok=figures["mae"] < CAMS_MAE_LIMIT, message=f"CAMS mean difference {figures['mae']}")
    check(
        ok=figures["maximum"] < CAMS_MAX_LIMIT,
        message=f"CAMS largest difference {figures['maximum']}",
    )
    check(
        ok=min(shifts.values()) > CAMS_SHIFT_MIN_MAE,
        message=f"a shifted hour matches as well as the real one: {shifts}",
    )
    return {"mae": figures["mae"], "max": figures["maximum"], "shift_mae": shifts}  # ty: ignore[invalid-return-type]


def cmd_cams(*, args: argparse.Namespace) -> int:
    """Write `inputs/cams_hourly_d1_d6.parquet`: hourly to 2026-11-01, then 15-minute means."""
    target = inputs() / "cams_hourly_d1_d6.parquet"
    if target.exists():
        print(f"{target} exists, skipped", flush=True)
        return 0
    hourly = pl.read_parquet(
        next(ML_EXPERIMENTS_DATA_DIR.glob("00620-*")) / "inputs"
        / "cams_demand_points_extended.parquet"
    ).filter(pl.col("site").is_in(mine.SITES))  # fmt: skip
    fifteen = (
        pl.read_parquet(
            next(ML_EXPERIMENTS_DATA_DIR.glob("00751-*"))
            / "cams15"
            / "cams_fifteen_minute_d1_d6_2026-07_to_2026-11.parquet"
        )
        .filter(pl.col("site").is_in(mine.SITES))
        .select("site", "time", "ghi_w_m2", "clear_sky_ghi_w_m2", "reliability")
    )
    from_fifteen = hourly_from_fifteen_minutes(fifteen=fifteen)
    overlap_hourly = hourly.filter(
        pl.col("time") >= CAMS_OVERLAP_FIRST, pl.col("time") <= CAMS_HOURLY_END
    )
    figures = cams_gate(hourly_file=overlap_hourly, from_fifteen=from_fifteen)
    check(
        ok=hourly["time"].max() == CAMS_HOURLY_END,
        message=f"the hourly CAMS file ends at {hourly['time'].max()}, not {CAMS_HOURLY_END}",
    )
    extension = (
        from_fifteen.filter(pl.col("time") > CAMS_HOURLY_END)
        .select(hourly.columns)
        .cast(hourly.schema)
    )
    out = pl.concat([hourly, extension]).sort("site", "time")
    last_time: Any = out["time"].max()
    check(
        ok=last_time >= datetime(2026, 12, 1, tzinfo=UTC),
        message="CAMS ends before 2026-12-01",
    )
    in751.atomic_write_parquet(frame=out, target=target)
    write_json(body=figures, target=checks_dir() / "cams.json")
    print(f"cams: {out.height:,} rows to {out['time'].max()}; gate {figures}", flush=True)
    return 0


# --- 6. trailing --------------------------------------------------------------------------------


def install_trailing_patches() -> None:
    """Point experiment 633's table builder at this experiment's summaries, CAMS, and grid end."""
    in751.install_trailing_patches()
    k633.ROOT = mine.experiment_root()  # ty: ignore[invalid-assignment]
    k633.GRID_END = mine.GRID_END  # ty: ignore[invalid-assignment]
    tables633.OUT = inputs() / "trailing437_nodes"
    tables633.CAMS = inputs() / "cams_hourly_d1_d6.parquet"
    inner = tables633.setup

    def setup() -> None:
        """Run experiment 633's setup, then reset the grid end it sets to 2026-11-30."""
        inner()
        f437.common.GRID_END = mine.GRID_END

    tables633.setup = setup


def cams_exempt(*, table: pl.DataFrame) -> pl.Series:
    """Return a mask of the rows whose origin day has no CAMS for the previous day."""
    days = [d.date() for d in mine.CAMS_MISSING_ORIGIN_DAYS]
    return pl.Series((pl.from_epoch(table["origin_us"], time_unit="us").dt.date()).is_in(days))


def non_finite_counts(*, table: pl.DataFrame) -> dict[str, int]:
    """Return the null and NaN counts of bundles T and S (CAMS columns: exempt origins excluded)."""
    exempt = cams_exempt(table=table)
    counts = {}
    for c in f437.BUNDLES["T"] + f437.BUNDLES["S"]:
        column = table.filter(~exempt)[c] if c in mine.CAMS_COLUMNS else table[c]
        counts[c] = int(column.null_count() + column.is_nan().sum())
    return counts


def build_tables() -> None:
    """Write the trailing tables as experiment 633's `build` does, with one stated exemption.

    Experiment 633's builder asserts that bundles T and S hold no null or NaN. The two previous-day
    CAMS columns of bundle S are NaN for the origins of `CAMS_MISSING_ORIGIN_DAYS`, because the CAMS
    file ends on 2026-12-01 00:00 and an origin's column is the CAMS mean of the whole previous UTC
    day. Those rows keep NaN here; every other column and row is gated as in experiment 633.
    """
    tables633.setup()
    tables633.OUT.mkdir(parents=True, exist_ok=True)
    local_date = f437.local_date_codes()
    daily = {"school": f437.school_columns(), "national": f437.national_daily()}
    for row in f437.prep.primaries().iter_rows(named=True):
        target = f437.table_path(site=row["site"])
        if target.exists():
            continue
        table = f437.site_table(row=row, local_date=local_date, daily=daily)
        exempt = cams_exempt(table=table)
        bad = non_finite_counts(table=table)
        check(ok=not any(bad.values()), message=f"{row['site']}: T or S bundle not finite {bad}")
        table.write_parquet(target)
        print(row["site"], table.height, "rows; exempt", int(exempt.sum()), flush=True)


def cmd_trailing(*, args: argparse.Namespace) -> int:
    """Write the thermal-lag and solar-gain tables to 2026-12-19 and gate them."""
    runs = run_dates(first=datetime(2020, 10, 15, tzinfo=UTC), last=LAST_RUN)
    folder = inputs() / "ens_summary_nodes"
    absent = [
        r
        for r in runs
        if r != in751.MISSING_RUN and not in751.run_path(folder=folder, run=r).exists()
    ]
    check(ok=not absent, message=f"{len(absent)} run summaries are missing, first {absent[:3]}")
    install_trailing_patches()
    build_tables()
    status = {}
    first_complete = int(datetime(2020, 10, 24, tzinfo=UTC).timestamp() * 1_000_000)
    new_from = int(NEW_RUNS_FIRST.timestamp() * 1_000_000)
    # Bundle C (national daily signals) may have been revised since experiment 751's build; B1 reads
    # bundles T and S only, so only those gate the comparison and bundle C is reported.
    columns = f437.BUNDLES["T"] + f437.BUNDLES["S"]
    other = [c for c in f437.INPUT_COLUMNS if c not in columns]
    for site in mine.SITES:
        mine_table = pl.read_parquet(inputs() / "trailing437_nodes" / f"{site}.parquet")
        reference = pl.read_parquet(in751.TRAILING_DIR / f"{site}.parquet").filter(
            pl.col("origin_us") >= first_complete
        )
        joined = reference.join(
            mine_table, on=["origin_us", "valid_us"], suffix="_n", how="inner", validate="1:1"
        )
        differing = in751.column_differences(joined=joined, columns=columns)
        beyond = {c: b for c, _, b, _ in differing if b}
        c_differing = in751.column_differences(joined=joined, columns=other)
        c_beyond = {c: b for c, _, b, _ in c_differing if b}
        new_rows = mine_table.filter(pl.col("origin_us") >= new_from)
        bad = non_finite_counts(table=new_rows)
        c_nulls = {
            c: int(new_rows[c].null_count())
            for c in f437.BUNDLES.get("C", [])
            if c in new_rows.columns
        }
        last_origin_us: Any = mine_table["origin_us"].max()
        status[site] = {
            "reference_rows": reference.height, "twins": joined.height,
            "columns_beyond_tolerance": beyond, "bundle_c_beyond_tolerance_reported": c_beyond,
            "new_rows": new_rows.height,
            "new_rows_nonfinite_T_S": bad, "new_rows_null_C_bundle": c_nulls,
            "last_origin": str(datetime.fromtimestamp(last_origin_us / 1e6, UTC)),
        }  # fmt: skip
        print(site, json.dumps(status[site]), flush=True)
        check(
            ok=reference.height == joined.height,
            message=f"{site}: rows of experiment 751's table lack a twin",
        )
        check(ok=not beyond, message=f"{site}: columns differ from experiment 751's: {beyond}")
        check(
            ok=new_rows.height > 0 and not any(bad.values()),
            message=f"{site}: T or S bundle not finite {bad}",
        )
        cams = [c for c in mine_table.columns if c.startswith("cams_prev_day")]
        kept = new_rows.filter(~cams_exempt(table=new_rows))
        check(
            ok=all(int(kept[c].null_count() + kept[c].is_nan().sum()) == 0 for c in cams),
            message=f"{site}: a cams_prev_day column is not finite in the new rows",
        )
        status[site]["cams_nan_rows_exempt"] = int(cams_exempt(table=new_rows).sum())
    write_json(body=status, target=checks_dir() / "trailing.json")
    return 0


# --- 7. rows ------------------------------------------------------------------------------------


def patch_redirect() -> None:
    """Make `e00633_common.redirect` point the observed power at this experiment's grid and end."""
    import e00087_common as common  # ty: ignore[unresolved-import]

    k633.GRID_END = mine.GRID_END  # ty: ignore[invalid-assignment]
    original = k633.redirect

    def redirect() -> None:
        """Run experiment 633's redirect, then use this experiment's observed power."""
        original()
        common.OBSERVED_PATH = inputs() / "observed.parquet"
        common.GRID_END = mine.GRID_END

    k633.redirect = redirect


def kept_columns() -> list[int]:
    """Return the positions of the 37 columns of a row matrix that the fits keep."""
    return list(data428.non_lag_layout()[0])


def rows_overlap_report(*, rebuilt: dict, stored: dict) -> dict[str, Any]:
    """Compare rebuilt rows with experiment 751's stored rows on the keys they share.

    The comparison covers the 37 kept columns and `lead`. The columns holding power (`y` and the
    lags) are excluded because series 28's sign differs between experiment 751's rows (built from
    experiment 607's grid) and this experiment's grid by design, and no fit reads them.
    """
    old_keys, new_keys = nodes633.row_key(stored), nodes633.row_key(rebuilt)
    order = np.argsort(old_keys)
    position = np.clip(np.searchsorted(old_keys[order], new_keys), 0, len(old_keys) - 1)
    hit = old_keys[order][position] == new_keys
    new_rows, old_rows = np.nonzero(hit)[0], order[position[hit]]
    keep = kept_columns()
    a = rebuilt["x"][new_rows][:, keep].astype(np.float64)
    b = stored["x"][old_rows][:, keep].astype(np.float64)
    scale = np.nanmax(np.abs(b), axis=0) if len(b) else np.ones(len(keep))
    beyond = int((np.isnan(a) != np.isnan(b)).sum()) + int(
        (np.abs(a - b) > in751.ROWS_RTOL * np.where(scale > 0, scale, 1.0)).sum()
    )
    lead_beyond = int((np.abs(rebuilt["lead"][new_rows] - stored["lead"][old_rows]) > 1e-4).sum())
    return {
        "twins": len(new_rows), "rebuilt_rows": len(new_keys),
        "values_beyond_tolerance": beyond, "lead_beyond_tolerance": lead_beyond,
        "new_keys": int((~hit).sum()),
    }  # fmt: skip


def append_rows(*, stored: dict, rebuilt: dict) -> dict[str, np.ndarray]:
    """Return experiment 751's rows unchanged, followed by the rebuilt rows with a new key.

    The new rows are sorted by origin and valid time. The old rows stay a byte-identical prefix.
    """
    old_keys = set(nodes633.row_key(stored).tolist())
    new_keys = nodes633.row_key(rebuilt)
    fresh = np.nonzero(~np.isin(new_keys, np.fromiter(old_keys, dtype=np.int64)))[0]
    fresh = fresh[np.lexsort((rebuilt["valid"][fresh], rebuilt["origin"][fresh]))]
    return {k: np.concatenate([stored[k], rebuilt[k][fresh]]) for k in stored}


def prefix_digest(*, arrays: dict[str, np.ndarray], n: int) -> str:
    """Return a SHA-256 of the first `n` rows of every array of a matrix."""
    digest = hashlib.sha256()
    for key in sorted(arrays):
        digest.update(np.ascontiguousarray(arrays[key][:n]).tobytes())
    return digest.hexdigest()


def scratch_summaries(*, first: datetime, last: datetime) -> Path:
    """Return a folder of links to the summaries of the runs `first` to `last`."""
    folder = inputs() / "rows_scratch" / f"summaries_{first:%Y%m%d}_{last:%Y%m%d}"
    folder.mkdir(parents=True, exist_ok=True)
    for run in run_dates(first=first, last=last):
        source = in751.run_path(folder=inputs() / "ens_summary_nodes", run=run)
        link = folder / source.name
        if source.exists() and not link.exists():
            link.symlink_to(source.resolve())
    return folder


def cmd_rows(*, args: argparse.Namespace) -> int:
    """Write the training matrices: experiment 751's rows unchanged, then the new runs' rows."""
    target_dir = inputs() / "raw" / "summary"
    target_dir.mkdir(parents=True, exist_ok=True)
    patch_redirect()
    in751.install_rows_patches()
    nodes633.OUT = inputs() / "ens_summary_nodes"  # ty: ignore[invalid-assignment]
    nodes633.RAW = target_dir  # ty: ignore[invalid-assignment]
    prep397.SUMMARY_DIR = scratch_summaries(first=ROWS_FIRST_RUN, last=LAST_RUN)
    reports = {}
    for site in mine.SITES:
        target = target_dir / f"{site}.npz"
        if target.exists():
            print(f"{site}: {target} exists, skipped", flush=True)
            continue
        with np.load(mine.E751_ROOT / "inputs" / "raw" / "summary" / f"{site}.npz") as handle:
            stored = {k: handle[k] for k in ("x", "y", "valid", "origin", "lead")}
        rebuilt = nodes633.build_site(site=site)["new"]  # ty: ignore[invalid-argument-type]
        report = rows_overlap_report(rebuilt=rebuilt, stored=stored)  # ty: ignore[invalid-argument-type]
        in_overlap = rebuilt["origin"] <= int(E751_LAST_RUN.replace(hour=9).timestamp() * 1_000_000)
        overlap = {k: v[in_overlap] for k, v in rebuilt.items()}  # ty: ignore[invalid-argument-type]
        report_overlap = rows_overlap_report(rebuilt=overlap, stored=stored)
        reports[site] = {"all": report, "origins_to_2026_10_31": report_overlap}
        print(site, json.dumps(reports[site]), flush=True)
        check(
            ok=report_overlap["values_beyond_tolerance"] == 0
            and report_overlap["lead_beyond_tolerance"] == 0
            and report_overlap["twins"] > 0,
            message=f"{site}: rebuilt rows differ from experiment 751's on {report_overlap}",
        )
        joined = append_rows(stored=stored, rebuilt=rebuilt)  # ty: ignore[invalid-argument-type]
        n_old = len(stored["y"])
        check(
            ok=prefix_digest(arrays=joined, n=n_old) == prefix_digest(arrays=stored, n=n_old),
            message=f"{site}: the old rows are not a byte-identical prefix",
        )
        partial = target.with_name(target.name + ".partial")
        with partial.open("wb") as handle:
            np.savez(handle, **joined)  # ty: ignore[invalid-argument-type]
        partial.replace(target)
        print(f"{site}: {len(joined['y']):,} rows ({len(joined['y']) - n_old:,} new)", flush=True)
    if reports:
        write_json(body=reports, target=checks_dir() / "rows.json")
    return 0


# --- 8. testrows --------------------------------------------------------------------------------


def build_test_site(
    *, site: str, first: datetime, last: datetime, n_origins: int
) -> dict[str, np.ndarray]:
    """Return the test matrix of a site: every half-hour of the origins `first` to `last`.

    A copy of `e00669_testrows.build_site` that reads this experiment's summaries and takes the
    origin range as arguments. The target `y` is NaN where no reading exists.
    """
    import e00087_common as common  # ty: ignore[unresolved-import]
    import e00087_fit_demand as fd  # ty: ignore[unresolved-import]

    k633.redirect()
    series, arrays = fd._series_and_arrays()
    row = next(r for r in series.iter_rows(named=True) if r["site"] == site)
    summary = (
        pl.scan_parquet(inputs() / "ens_summary_nodes" / "init=*.parquet")
        .filter(pl.col("time_series_id") == row["time_series_id"])
        .filter(
            (pl.col("power_fcst_init_time") >= first.replace(hour=9))
            & (pl.col("power_fcst_init_time") <= last.replace(hour=9))
        )
        .collect()
    )
    got = summary["power_fcst_init_time"].n_unique()
    check(ok=got == n_origins, message=f"{site}: {got} origins, expected {n_origins}")
    idx = np.asarray(common.grid_index(times=summary["valid_time"]))
    power = common.take(values=arrays[site].power, index=idx) * row["effective_capacity_mw"]
    rows = summary.with_columns(power=pl.Series(power).cast(pl.Float32))
    rows = rows.filter(pl.col("valid_time") > pl.col("power_fcst_init_time"))
    rows = common.with_derived(frame=rows, latitude=row["latitude"], longitude=row["longitude"])
    rows = rows.with_columns(
        lead_hours=(pl.col("valid_time") - pl.col("power_fcst_init_time")).dt.total_minutes() / 60.0
    )
    rows = fd.add_lags(frame=rows, power=arrays[site].power, a7=False)
    rows = rows.with_columns(capacity=pl.lit(float(row["effective_capacity_mw"])))
    x = prep397.feature_matrix(frame=rows, scheme="summary")
    return {
        "x": x,
        "y": (rows["power"] / rows["capacity"]).to_numpy().astype(np.float32),
        "valid": rows["valid_time"].dt.epoch("us").to_numpy(),
        "origin": rows["power_fcst_init_time"].dt.epoch("us").to_numpy(),
        "lead": rows["lead_hours"].to_numpy().astype(np.float32),
    }


def gate_test_rows(*, site: str, built: dict[str, np.ndarray]) -> dict[str, Any]:
    """Gate the rows of origins 2026-05-01 to 2026-10-31 on experiment 750's stored test rows."""
    stored_path = mine.E750_ARM_R / "inputs" / "raw_test" / "summary" / f"{site}.npz"
    check(ok=stored_path.exists(), message=f"{stored_path} is missing")
    lo = int(GATE_ORIGINS_FIRST.replace(hour=9).timestamp() * 1_000_000)
    hi = int(GATE_ORIGINS_LAST.replace(hour=9).timestamp() * 1_000_000)
    with np.load(stored_path) as handle:
        stored = {k: handle[k] for k in ("x", "valid", "origin", "lead")}
    keep = kept_columns()
    mine_sel = np.nonzero((built["origin"] >= lo) & (built["origin"] <= hi))[0]
    old_sel = np.nonzero((stored["origin"] >= lo) & (stored["origin"] <= hi))[0]
    a = {k: built[k][mine_sel] for k in ("valid", "origin", "lead")} | {
        "x": built["x"][mine_sel][:, keep]
    }
    b = {k: stored[k][old_sel] for k in ("valid", "origin", "lead")} | {
        "x": stored["x"][old_sel][:, keep]
    }
    order_a = np.lexsort((a["valid"], a["origin"]))
    order_b = np.lexsort((b["valid"], b["origin"]))
    same_keys = (
        len(order_a) == len(order_b)
        and np.array_equal(a["origin"][order_a], b["origin"][order_b])
        and np.array_equal(a["valid"][order_a], b["valid"][order_b])
    )
    check(ok=bool(same_keys), message=f"{site}: test-row keys differ from experiment 750's")
    same_x = np.array_equal(a["x"][order_a], b["x"][order_b], equal_nan=True)
    check(ok=same_x, message=f"{site}: test-row columns differ from experiment 750's")
    return {"rows": len(order_a), "keys_equal": True, "kept_columns_equal": True}


def cmd_testrows(*, args: argparse.Namespace) -> int:
    """Write `inputs/raw_test` (760 origins) and `inputs/raw_ship` (4 origins), and gate them."""
    patch_redirect()
    last_dev = mine.FIRST_ORIGIN_DAY + timedelta(days=mine.N_ORIGINS - 1)
    last_ship = mine.SHIP_FIRST_ORIGIN_DAY + timedelta(days=mine.N_SHIP_ORIGINS - 1)
    jobs = (
        ("raw_test", mine.FIRST_ORIGIN_DAY, last_dev, mine.N_ORIGINS),
        ("raw_ship", mine.SHIP_FIRST_ORIGIN_DAY, last_ship, mine.N_SHIP_ORIGINS),
    )
    report = {}
    for folder, first, last, n_origins in jobs:
        for site in mine.SITES:
            target = inputs() / folder / "summary" / f"{site}.npz"
            if target.exists():
                continue
            built = build_test_site(site=site, first=first, last=last, n_origins=n_origins)
            if folder == "raw_test":
                report[site] = gate_test_rows(site=site, built=built)
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".partial.npz")
            np.savez(partial, **built)  # ty: ignore[invalid-argument-type]
            partial.replace(target)
            print(f"{folder} {site}: {len(built['y']):,} rows", flush=True)
    if report:
        write_json(body=report, target=checks_dir() / "testrows.json")
    return 0


# --- 9 and 10. step check and hashes ------------------------------------------------------------


def cmd_step_check(*, args: argparse.Namespace) -> int:
    """Rerun experiment 707's ENS step check on the extended matrices (report only)."""
    patch_redirect()
    in751.RAW_DIR = inputs() / "raw"  # ty: ignore[invalid-assignment]
    import e00707_common as common707  # ty: ignore[unresolved-import]

    common707.GRID_END = mine.GRID_END  # ty: ignore[invalid-assignment]
    status = in751.cmd_step_check(args=args)
    print(f"step check exit status {status} (report only)", flush=True)
    return 0


def input_hashes() -> dict[str, str]:
    """Return the SHA-256 of every file under `inputs/`, links followed, scratch folders skipped."""
    out = {}
    for path in sorted(inputs().rglob("*")):
        relative = path.relative_to(inputs())
        if relative.parts[0] in {"rows_scratch", "check_summaries"} or not path.is_file():
            continue
        with path.open("rb") as handle:
            out[str(relative)] = hashlib.file_digest(handle, "sha256").hexdigest()
    return out


def cmd_hashes(*, args: argparse.Namespace) -> int:
    """Write `checks/input_hashes.json`."""
    write_json(body=input_hashes(), target=checks_dir() / "input_hashes.json")
    return 0


def cmd_compare_hashes(*, args: argparse.Namespace) -> int:
    """Compare the inputs with `checks/input_hashes.json`; exit 4 if a file changed."""
    recorded = json.loads((checks_dir() / "input_hashes.json").read_text())
    now = input_hashes()
    changed = sorted(k for k in set(recorded) | set(now) if recorded.get(k) != now.get(k))
    check(ok=not changed, message=f"{len(changed)} input files changed, first {changed[:3]}")
    print(f"{len(now)} input files unchanged", flush=True)
    return 0


# --- command line -------------------------------------------------------------------------------

HANDLERS: Final[dict[str, Any]] = {
    "observed": cmd_observed, "flags": cmd_flags, "check-summaries": cmd_check_summaries,
    "summaries": cmd_summaries, "cams": cmd_cams, "trailing": cmd_trailing, "rows": cmd_rows,
    "testrows": cmd_testrows, "step-check": cmd_step_check, "hashes": cmd_hashes,
    "compare-hashes": cmd_compare_hashes,
}  # fmt: skip


def parse_args(*, argv: list[str]) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    parser.add_argument("command", choices=tuple(HANDLERS))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="build only the first N runs")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(argv)


def gate(*, args: argparse.Namespace) -> None:
    """Apply the root rules and the review gate of the data phase."""
    root = mine.experiment_root()
    if args.smoke:
        if mine.under_data_dir(path=root) or not root.is_relative_to(mine.REPO_DIR):
            msg = "a smoke run writes under the repository's .claude/scratch; set E760_ROOT there"
            raise k740.GateError(msg)
    elif root.resolve() != mine.DATA_DIR.resolve():
        msg = f"a real run writes into {mine.DATA_DIR}, not {root}"
        raise k740.IsolationError(msg)
    mine.require_marker(
        marker="code_review" if args.smoke else "data_review", script="e760/e00760_data.py"
    )


def main() -> None:
    """Run one command under the failure guard."""
    args = parse_args(argv=sys.argv[1:])

    def run() -> None:
        gate(args=args)
        status = HANDLERS[args.command](args=args)
        if status:
            raise mine.GateFailedError(f"{args.command} exited with status {status}")

    raise SystemExit(mine.run_guarded(phase=f"data {args.command}", arm="-", main=run))


if __name__ == "__main__":
    main()
