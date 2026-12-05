# ruff: noqa: E402
"""Build experiment 765's solar inputs, arm SR: experiment 745's arm PM with SW-R shortwave.

Every input is experiment 745's arm PM (`e00745_solar_inputs.py`, which describes the rows, the 18
inputs, the daylight flags, and the training target read from experiment 666's stored inputs)
except one: each of the 51 members' half-hour shortwave comes from experiment 744's SW-R
(`e00744_interp.shortwave_smooth_rescale`, a PCHIP clear-sky index times a PCHIP correction factor
that keeps every window's mean) instead of production's `_resample_radiation`. Longwave,
temperature, dew point, surface pressure, precipitation, and the 10 m wind components still pass
through `ml_core.features._nwp._upsample_nwp_to_half_hourly`, exactly as arm PM's do. The changed
columns are `ghi_mean`, `ghi_sd`, `pl_mean`, `pl_sd`, `cell_mean`, and `cell_sd`. The script
asserts that the row keys, the daylight flags, and the null pattern of `actual` equal arm PM's.

Every run is resampled from its own windows alone (`e00765_sw_r.py`), so every input is known at the
run's origin (12:00 UTC on the run's day).

Each farm's file has a code-hash stamp; a rerun skips a file whose stamp matches and refuses to
overwrite one whose stamp differs.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=<the 00666, 00742, 00743, 00744, 00745, and 00765 folders, colon-separated> \
        OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 \
        -p OOMPolicy=continue taskset -c 8-11 .venv/bin/python \
        ml-experiments/00765-*/e00765_solar_inputs.py [--sites A] \
        [--init-from 2025-07-01 --init-to 2025-08-31]
"""

import argparse
import os
import resource
import time
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_solar_inputs as old
import e00742_solar_inputs as e742  # ty: ignore[unresolved-import]
import e00743_solar_inputs as e743  # ty: ignore[unresolved-import]
import e00744_interp as interp  # ty: ignore[unresolved-import]
import e00745_solar_inputs as e745  # ty: ignore[unresolved-import]
import e00765_common as paths
import e00765_sw_r as sw
import ml_core.features._nwp as nwp
import ml_core.features._radiation as radiation
import polars as pl
from studies.pv_dataset import pv_sites

paths.require_attributes(
    required={
        old: ("NWP_URI", "INPUTS", "nearest_cell", "read_members", "archive_gaps", "sun_grid"),
        e745: (
            "read_native",
            "upsample",
            "day_tables",
            "production_inputs",
            "check_rows",
            "EXTRA_INPUTS",
        ),
        common: ("ENS_START", "SOLAR_INIT_END", "MEMBERS", "SOLAR_DIR"),
        sw: ("resample_ghi", "ResampleStats"),
    }
)

SCRIPTS = (
    paths.CODE_DIR / "e00765_solar_inputs.py",
    paths.CODE_DIR / "e00765_common.py",
    paths.CODE_DIR / "e00765_sw_r.py",
    *(
        Path(str(module.__file__))
        for module in (common, old, e742, e743, interp, e745, nwp, radiation)
    ),
)
"""This script, its helpers, and the source of every module whose code builds the rows."""


def sr_ghi(
    *, native: pl.DataFrame, time_series_id: int, latitude: float, longitude: float
) -> tuple[tuple[pl.DataFrame, object], sw.ResampleStats]:
    """Return each member's SW-R half-hour shortwave, keyed by `gidx`, and the iteration counts."""
    stamps = native.select("init_time", "valid_time").unique(maintain_order=True)
    ghi = (
        native["downward_short_wave_radiation_flux_surface"]
        .cast(pl.Float64)
        .to_numpy()
        .reshape(-1, common.MEMBERS)
    )
    stats = sw.ResampleStats()
    result = sw.resample_ghi(
        method="SW-R",
        ghi_p=ghi,
        keys=stamps.with_row_index("idx"),
        time_series_id=time_series_id,
        latitude=latitude,
        longitude=longitude,
        stats=stats,
    )
    return result, stats


def build_farm(*, site: str, init_from: datetime | None, init_to: datetime | None) -> None:
    """Write one farm's file of arm SR's inputs; raise on archive gaps."""
    started = time.time()
    folder = paths.solar_inputs_dir(inputs="SR")
    out = folder / f"{site}.parquet"
    stamp = paths.code_stamp(scripts=SCRIPTS, options=f"site={site} from={init_from} to={init_to}")
    if not paths.claim(path=out, stamp=stamp):
        print(f"SR {site}: up to date", flush=True)
        return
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
    in_slice = pl.lit(value=True)
    if init_from is not None:
        in_slice &= pl.col("init_time") >= init_from
    if init_to is not None:
        in_slice &= pl.col("init_time") <= init_to
    keys, _ghi_p, _temp_p, _speed_p = old.read_members(cell=cell)
    gaps = old.archive_gaps(site=site, stamps=keys)
    if gaps:
        msg = "the archive lacks stamps with 51 members:\n" + "\n".join(gaps)
        raise ValueError(msg)
    grid = old.sun_grid(latitude=row["latitude"], longitude=row["longitude"])
    stamp_keys = keys.rename({"valid_time": "period_end"})
    days = [t.filter(in_slice) for t in e745.day_tables(grid=grid, stamp_keys=stamp_keys)]
    native = e745.read_native(cell=cell).filter(in_slice)
    up_keys, values = e745.upsample(
        native=native,
        time_series_id=row["time_series_id"],
        latitude=row["latitude"],
        longitude=row["longitude"],
    )
    sr, stats = sr_ghi(
        native=native,
        time_series_id=row["time_series_id"],
        latitude=row["latitude"],
        longitude=row["longitude"],
    )
    rows = pl.concat(days)
    computed = e745.production_inputs(rows=rows, keys=up_keys, values=values, spline=sr)
    table = rows.join(computed, on=["init_time", "time"], how="left", validate="1:1").with_columns(
        lead_hours=(pl.col("time") - pl.col("init_time")).dt.total_minutes() / 60.0
    )
    stored = (
        pl.scan_parquet(common.SOLAR_DIR / f"{site}.parquet")
        .filter(in_slice)
        .select("init_time", "time", "actual")
        .collect()
        .sort("init_time", "time")
    )
    table = (
        table.join(stored, on=["init_time", "time"], how="left", validate="1:1")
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
                name: pl.col(name).cast(pl.Float32) if name in e745.EXTRA_INPUTS else pl.col(name)
                for name in old.INPUTS
                if name != "lead_hours"
            },
            actual="actual",
        )
        .sort("init_time", "time")
    )
    e745.check_rows(site=site, table=table, stored=stored)
    check_against_pm(site=site, table=table, in_slice=in_slice)
    folder.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out.with_suffix(".tmp"))
    out.with_suffix(".tmp").rename(out)
    paths.write_stamp(path=out, stamp=stamp)
    print(
        f"SR {site}: {table.height:,} rows, cell {cell}, {stats.runs} runs, rescale iterations "
        f"{stats.iterations / max(stats.runs, 1):.1f} per run (most {stats.max_iterations}), "
        f"{time.time() - started:.0f} s, peak memory "
        f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB",
        flush=True,
    )


def check_against_pm(*, site: str, table: pl.DataFrame, in_slice: pl.Expr) -> None:
    """Raise unless arm SR's rows, flags, and the 11 non-shortwave inputs equal arm PM's.

    Only the six columns that depend on shortwave may differ: `ghi_mean`, `ghi_sd`, `pl_mean`,
    `pl_sd`, `cell_mean`, and `cell_sd`.
    """
    shortwave = {"ghi_mean", "ghi_sd", "pl_mean", "pl_sd", "cell_mean", "cell_sd"}
    pm = (
        pl.scan_parquet(paths.solar_inputs_dir(inputs="PM") / f"{site}.parquet")
        .filter(in_slice)
        .collect()
        .sort("init_time", "time")
    )
    keep = ["init_time", "time", "day", "daylight", "daylight_window", "actual"]
    if not table.select(keep).equals(pm.select(keep), null_equal=True):
        msg = f"{site}: arm SR's row keys, daylight flags, or actual differ from arm PM's"
        raise AssertionError(msg)
    if table["ghi_mean"].equals(pm["ghi_mean"], null_equal=True):
        msg = f"{site}: arm SR's ghi_mean equals arm PM's, so SW-R was not applied"
        raise AssertionError(msg)
    for name in old.INPUTS:
        if name in shortwave:
            continue
        if not table[name].equals(pm[name], null_equal=True):
            msg = f"{site}: input {name} differs between arm SR and arm PM"
            raise AssertionError(msg)


def main() -> None:
    """Build arm SR's inputs for the chosen farms."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites", nargs="+", default=pv_sites()["site"].to_list())
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--init-to", type=str, default=None)
    args = parser.parse_args()

    def parse(text: str | None) -> datetime | None:
        return None if text is None else datetime.fromisoformat(text).replace(tzinfo=UTC)

    for site in args.sites:
        build_farm(site=site, init_from=parse(args.init_from), init_to=parse(args.init_to))


if __name__ == "__main__":
    paths.guarded_main(main)
