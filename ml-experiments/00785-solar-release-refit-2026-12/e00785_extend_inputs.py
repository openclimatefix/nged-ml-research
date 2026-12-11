# ruff: noqa: E402
"""Extend experiment 745's arm PM solar inputs to the runs of 2026-11-01 to 2026-12-10.

Experiment 745's stored arm PM inputs (`solar_inputs/PM`) hold the 00 UTC runs from 2024-04-01 to
2026-10-31. The release refit at 2026-12-01 trains on valid times up to 2026-11-30 and forecasts
the runs from 2026-12-01, so it needs rows for the later runs. This script builds those rows with
experiment 745's own functions (`read_native`'s query, `upsample`, `day_tables`,
`production_inputs`), which apply production's `_upsample_nwp_to_half_hourly` to every member, and
joins the observed power the way experiment 666 did: `actual` is the cleaned power of
`studies.power.scan_power` over the farm's effective capacity, at the half-hour's end label, null
where unobserved.

A run is kept only when every stamp up to lead 348 hours has all 51 members (leads 9 to 144 hours
every 3 hours, then 150 to 348 hours every 6 hours). The script prints each run it drops. The
weather of a half-hour comes from its own run only, and every row's half-hour ends 12 to 347.5
hours after the run, so no input is later than the run's own forecast.

- **Extension build** (default): writes `ext/PM/<farm>.parquet` in experiment 785's data folder.
- **`--merge`**: concatenates experiment 745's stored rows (runs to 2026-10-31) and the extension
  into `<out>/solar_inputs/PM/<farm>.parquet`, with a stamp, so that experiment 745's unedited fit
  script reads them through `E00745_DATA_DIR=<out>`.
- **`--check-overlap`**: rebuilds the runs of 2026-10-17 to 2026-10-31 with the same code and
  prints the largest relative difference from experiment 745's stored rows of those runs, per input
  column, and the number of rows whose `actual` differs.

```bash
export DATA_PATH_INTERNAL=PATH_TO_THE_INTERNAL_DATA_FOLDER
PYTHONPATH=ml-experiments/00666-SLUG:ml-experiments/00742-SLUG:ml-experiments/00743-SLUG:\
ml-experiments/00745-SLUG uv run --no-sync python e00785_extend_inputs.py \
    [--check-overlap|--merge FOLDER]
```
"""

import argparse
import hashlib
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_solar_inputs as old
import e00745_common as paths  # ty: ignore[import-not-found]
import e00745_solar_inputs as base  # ty: ignore[import-not-found]
import ml_core.features._nwp as nwp
import ml_core.features._radiation as radiation
import numpy as np
import polars as pl
from studies.power import scan_power
from studies.pv_dataset import pv_sites
from studies.sources import ML_EXPERIMENTS_DATA_DIR

paths.require_attributes(
    required={
        base: ("upsample", "day_tables", "production_inputs", "NATIVE", "EXTRA_INPUTS"),
        old: ("nearest_cell", "sun_grid", "NWP_URI", "INPUTS"),
        common: (
            "ENS_START",
            "SOLAR_INIT_END",
            "SOLAR_GRID_END",
            "MEMBERS",
            "THREE_HOURLY_UNTIL_HOURS",
        ),
    }
)

EXTENSION_FIRST_RUN: Final[datetime] = datetime(2026, 11, 1, tzinfo=UTC)
LAST_RUN: Final[datetime] = datetime(2026, 12, 10, tzinfo=UTC)
CHECK_FIRST_RUN: Final[datetime] = datetime(2026, 10, 17, tzinfo=UTC)
CHECK_LAST_RUN: Final[datetime] = datetime(2026, 10, 31, tzinfo=UTC)
RUN_END: Final[datetime] = LAST_RUN + timedelta(days=1)
GRID_END: Final[datetime] = datetime(2026, 12, 28, tzinfo=UTC)
"""The last 00 UTC run's half-hours end 348 hours after it, so the sun grid runs past 2026-12-24."""
CHECK_TOLERANCE: Final[float] = 1e-6
RUN_ROWS: Final[int] = 14 * 48
"""Half-hours of one run: 14 day bands of 48."""
EXPERIMENT_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00785-solar-release-refit-2026-12"
EXTENSION_DIR: Final[Path] = EXPERIMENT_DIR / "ext" / "PM"
CHECK_DIR: Final[Path] = EXPERIMENT_DIR / "ext" / "check"
STORED_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR
    / "00745-ens-interpolation-fast-path-for-shipping-models"
    / "solar_inputs"
    / "PM"
)
"""Experiment 745's stored arm PM inputs, read only."""
EXPECTED_LEADS_HOURS: Final[tuple[int, ...]] = (
    *range(0, common.THREE_HOURLY_UNTIL_HOURS + 1, 3),
    *range(150, 361, 6),
)
SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    *(Path(str(module.__file__)) for module in (paths, base, old, common, nwp, radiation)),
)


def read_native_window(*, cell: int, first: datetime, last: datetime) -> pl.DataFrame:
    """Return the native rows of `base.NATIVE` at one cell for the runs `first` to `last`.

    Args:
        cell: The H3 cell of the farm.
        first: The first 00 UTC run wanted.
        last: The last 00 UTC run wanted.

    Returns:
        The rows of stamps that have all 51 members, sorted by run, valid time, and member.
    """
    raw = (
        pl.scan_delta(old.NWP_URI)
        .filter(
            (pl.col("h3_index") == cell)
            & (pl.col("init_time") >= first)
            & (pl.col("init_time") <= last)
        )
        .select("init_time", "valid_time", "ensemble_member", *base.NATIVE)
        .collect()
    )
    complete = (
        raw.group_by("init_time", "valid_time")
        .len()
        .filter(pl.col("len") == common.MEMBERS)
        .select("init_time", "valid_time")
    )
    return raw.join(complete, on=["init_time", "valid_time"], how="semi").sort(
        "init_time", "valid_time", "ensemble_member"
    )


def complete_runs(*, native: pl.DataFrame, first: datetime, last: datetime) -> list[datetime]:
    """Return the runs `first` to `last` that have every expected stamp, and print the others."""
    stamps = native.select("init_time", "valid_time").unique()
    present = (
        stamps.with_columns(
            lead_h=((pl.col("valid_time") - pl.col("init_time")).dt.total_hours()).cast(pl.Int64)
        )
        .group_by("init_time")
        .agg(pl.col("lead_h"))
    )
    have = {row["init_time"]: set(row["lead_h"]) for row in present.iter_rows(named=True)}
    keep = []
    for run in pl.datetime_range(first, last, interval="1d", time_zone="UTC", eager=True):
        missing = sorted(set(EXPECTED_LEADS_HOURS) - have.get(run, set()))
        if missing:
            print(
                f"  dropped run {run:%Y-%m-%d}: {len(missing)} of {len(EXPECTED_LEADS_HOURS)} "
                f"stamps lack 51 members (first lead {missing[0]} h, last lead {missing[-1]} h)",
                flush=True,
            )
        else:
            keep.append(run)
    return keep


def observed(*, time_series_id: int, effective_capacity_mw: float) -> pl.DataFrame:
    """Return the farm's cleaned power over its effective capacity, as `time` and `actual`."""
    return (
        scan_power()
        .filter(pl.col("time_series_id") == time_series_id)
        .select("time", actual=pl.col("power") / effective_capacity_mw)
        .collect()
    )


def build_rows(*, site: str, first: datetime, last: datetime) -> pl.DataFrame:
    """Return arm PM's rows of the complete runs `first` to `last`, laid out as experiment 745's.

    Args:
        site: The farm's label.
        first: The first 00 UTC run wanted.
        last: The last 00 UTC run wanted.

    Returns:
        One row per half-hour of each complete run, with experiment 745's columns.
    """
    common.SOLAR_INIT_END = RUN_END  # ty: ignore[invalid-assignment]
    common.SOLAR_GRID_END = GRID_END  # ty: ignore[invalid-assignment]
    row = pv_sites().filter(pl.col("site") == site).row(0, named=True)
    store_cells = (
        pl.scan_delta(old.NWP_URI)
        .filter(pl.col("init_time") == common.ENS_START)
        .select("h3_index")
        .unique()
        .collect()["h3_index"]
        .to_list()
    )
    cell = old.nearest_cell(latitude=row["latitude"], longitude=row["longitude"], cells=store_cells)
    native = read_native_window(cell=cell, first=first, last=last)
    runs = complete_runs(native=native, first=first, last=last)
    native = native.filter(pl.col("init_time").is_in(runs))
    keys, values = base.upsample(
        native=native,
        time_series_id=row["time_series_id"],
        latitude=row["latitude"],
        longitude=row["longitude"],
    )
    grid = old.sun_grid(latitude=row["latitude"], longitude=row["longitude"])
    stamp_keys = (
        native.select("init_time", period_end="valid_time")
        .unique(maintain_order=True)
        .with_row_index("idx")
    )
    rows = pl.concat(base.day_tables(grid=grid, stamp_keys=stamp_keys)).filter(
        pl.col("init_time").is_in(runs)
    )
    computed = base.production_inputs(rows=rows, keys=keys, values=values, spline=None)
    table = rows.join(computed, on=["init_time", "time"], how="left", validate="1:1").with_columns(
        lead_hours=(pl.col("time") - pl.col("init_time")).dt.total_minutes() / 60.0
    )
    actual = observed(
        time_series_id=row["time_series_id"], effective_capacity_mw=row["effective_capacity_mw"]
    )
    table = (
        table.join(actual, on="time", how="left", validate="m:1")
        .select(
            series=pl.lit(site),
            time_series_id=pl.lit(row["time_series_id"]).cast(pl.Int32),
            init_time="init_time",
            time="time",
            day="day",
            lead_hours="lead_hours",
            daylight="daylight",
            daylight_window="daylight_window",
            **{
                name: pl.col(name).cast(pl.Float32) if name in base.EXTRA_INPUTS else pl.col(name)
                for name in old.INPUTS
                if name != "lead_hours"
            },
            actual="actual",
        )
        .sort("init_time", "time")
    )
    check_rows(site=site, table=table)
    return table


def check_rows(*, site: str, table: pl.DataFrame) -> None:
    """Raise unless every row is 12 to 347.5 hours after a 00 UTC run and daylight rows are full.

    Args:
        site: The farm's label, for the message.
        table: The rows built by `build_rows`.

    Raises:
        AssertionError: When a half-hour lies outside leads 12 to 347.5 hours or a run is not
            00 UTC.
        ValueError: When a daylight row lacks an input.
    """
    per_run = table.group_by("init_time").len()["len"]
    if (per_run != RUN_ROWS).any():
        msg = f"{site}: a run does not have {RUN_ROWS} rows"
        raise AssertionError(msg)
    lead = table["time"] - table["init_time"]
    if not ((lead >= base.FIRST_LEAD) & (lead <= base.LAST_LEAD)).all():
        msg = f"{site}: a half-hour lies outside leads 12 to 347.5 hours of its run"
        raise AssertionError(msg)
    if (table["init_time"].dt.hour() != 0).any():
        msg = f"{site}: a run is not a 00 UTC run"
        raise AssertionError(msg)
    missing = table.filter(pl.col("daylight")).select(pl.col(list(old.INPUTS)).null_count()).row(0)
    if any(missing):
        msg = f"{site}: daylight rows with missing inputs: {missing}"
        raise ValueError(msg)


def write_table(*, table: pl.DataFrame, out: Path, options: str) -> None:
    """Write `table` atomically with a code-hash stamp; skip when the stamp matches."""
    stamp = paths.code_stamp(scripts=SCRIPTS, options=options)
    if not paths.claim(path=out, stamp=stamp):
        print(f"{out.name}: up to date", flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out.with_suffix(".tmp"))
    out.with_suffix(".tmp").rename(out)
    paths.write_stamp(path=out, stamp=stamp)
    print(f"{out}: {table.height:,} rows", flush=True)


def compare_with_stored(*, site: str, table: pl.DataFrame) -> None:
    """Print the largest relative difference of each input from experiment 745's stored rows."""
    stored = pl.read_parquet(STORED_DIR / f"{site}.parquet").join(
        table.select("init_time").unique(), on="init_time", how="semi"
    )
    joined = stored.join(table, on=["init_time", "time"], how="inner", suffix="_new")
    if joined.height != stored.height or joined.height != table.height:
        msg = f"{site}: stored {stored.height}, rebuilt {table.height}, joined {joined.height}"
        raise AssertionError(msg)
    worst: dict[str, float] = {}
    for name in (*old.INPUTS, "actual", "day"):
        a = joined[name].cast(pl.Float64).to_numpy()
        b = joined[f"{name}_new"].cast(pl.Float64).to_numpy()
        newly_observed = np.isnan(a) & np.isfinite(b) & (name == "actual")
        if (np.isfinite(a) != (np.isfinite(b) & ~newly_observed)).any():
            worst[name] = float("inf")
            continue
        both = np.isfinite(a) & np.isfinite(b)
        relative = np.abs(a[both] - b[both]) / np.maximum(1.0, np.abs(a[both]))
        worst[name] = float(relative.max()) if both.any() else 0.0
    flags = int((joined["daylight"] != joined["daylight_new"]).sum()) + int(
        (joined["daylight_window"] != joined["daylight_window_new"]).sum()
    )
    newly_observed = int((joined["actual"].is_null() & joined["actual_new"].is_not_null()).sum())
    top = max(worst, key=worst.__getitem__)
    print(
        f"check {site}: {joined.height:,} rows; largest relative difference {worst[top]:.2e} "
        f"({top}); within {CHECK_TOLERANCE:g}: {worst[top] <= CHECK_TOLERANCE}; flags that "
        f"differ: {flags}; rows of actual observed only since experiment 745's build: "
        f"{newly_observed}",
        flush=True,
    )
    for name, value in worst.items():
        if value > CHECK_TOLERANCE:
            print(f"  {name}: {value:.3e}", flush=True)
    if worst[top] > CHECK_TOLERANCE or flags:
        msg = f"{site}: the rebuilt rows differ from experiment 745's stored rows"
        raise AssertionError(msg)


def merge(*, site: str, out_root: Path) -> None:
    """Write experiment 745's rows and the extension of one farm as one file with a stamp."""
    stored = pl.read_parquet(STORED_DIR / f"{site}.parquet")
    extension = pl.read_parquet(EXTENSION_DIR / f"{site}.parquet")
    if (
        extension.select(pl.col("init_time").min()).item()
        <= stored.select(pl.col("init_time").max()).item()
    ):
        msg = f"{site}: the extension overlaps experiment 745's runs"
        raise AssertionError(msg)
    if stored.schema != extension.schema:
        msg = f"{site}: the schemas differ: {stored.schema} against {extension.schema}"
        raise AssertionError(msg)
    table = pl.concat([stored, extension], how="vertical")
    write_table(
        table=table.sort("init_time", "time"),
        out=out_root / "solar_inputs" / "PM" / f"{site}.parquet",
        options=(
            f"merge site={site} last_run={LAST_RUN} "
            f"{hashlib.sha256((STORED_DIR / f'{site}.parquet').read_bytes()).hexdigest()} "
            f"{hashlib.sha256((EXTENSION_DIR / f'{site}.parquet').read_bytes()).hexdigest()}"
        ),
    )


def main() -> None:
    """Build the extension, check the overlap, or merge, for the chosen farms."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites", nargs="+", default=pv_sites()["site"].to_list())
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-overlap", action="store_true")
    mode.add_argument("--merge", type=Path, default=None, help="A new, empty output data folder.")
    args = parser.parse_args()
    for site in args.sites:
        if args.merge is not None:
            merge(site=site, out_root=args.merge)
        elif args.check_overlap:
            table = build_rows(site=site, first=CHECK_FIRST_RUN, last=CHECK_LAST_RUN)
            write_table(
                table=table,
                out=CHECK_DIR / f"{site}.parquet",
                options=f"check site={site} {CHECK_FIRST_RUN} {CHECK_LAST_RUN}",
            )
            compare_with_stored(site=site, table=table)
        else:
            table = build_rows(site=site, first=EXTENSION_FIRST_RUN, last=LAST_RUN)
            write_table(
                table=table,
                out=EXTENSION_DIR / f"{site}.parquet",
                options=f"extension site={site} {EXTENSION_FIRST_RUN} {LAST_RUN}",
            )


if __name__ == "__main__":
    paths.guarded_main(main)
