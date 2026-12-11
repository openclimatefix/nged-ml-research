# ruff: noqa: D103, E501
"""Experiment 787: extend the inputs of the 2 grid supply points to 2026-12-07 (CPU, weather and power).

Copies the build steps of experiment 633 (`e00633_frames.py`, `e00633_nodes.py`, `e00633_tables.py`)
and experiment 669 (`e00669_testrows.py`) with the dates moved, so that experiment 787's refit at
2026-12-08 00:00 UTC reads inputs that run to the runs of 2026-12-07. Nothing under another
experiment's folder is written: every output goes to `inputs/` and `frames/` of this experiment's
data folder, and the earlier files are linked in.

Commands (run with the `PYTHONPATH` that `ml-experiments/00524*/env.sh` sets):

- `frames [--workers N]`: the 51-member half-hourly weather of the 4 nodes (D1, D6, D13, D17), for the
  runs of 2026-11-01 to 2026-12-07, with the production interpolation that experiment 633 used
  (`ml_core.features._nwp._upsample_nwp_to_half_hourly`, through experiment 48's `_half_hourly_rows`).
- `summaries`: the ensemble mean and standard deviation of each node, one file per run, into
  `inputs/ens_summary_nodes`, which also links every earlier run's file (experiment 633's folder).
- `tables`: experiment 437's thermal-lag and solar-gain table of each node (`inputs/trailing437_nodes`),
  rebuilt over the extended summaries and the CAMS demand-point table that experiment 774 extended to
  2026-12-03, with the grid to 2026-12-31. `check-tables` compares every key that experiment 633's
  stored table also holds.
- `raw`: the raw training matrix of D1 and D6 (`inputs/raw/summary`), experiment 633's matrix
  plus the rows of the runs after 2026-10-31.
- `raw-test`: the test matrix (every half-hour) of D1 and D6 for the origins 2026-12-01 to
  2026-12-07 (`arm_R/inputs/raw_test/summary`, where experiment 669's fold code reads it), for the
  prediction pass of the fixtures.
- `check-observed`: experiment 774's observed-power grid equals experiment 740's arm R grid on
  every key both hold (series 27 and 28).
"""

import argparse
import itertools
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

ROOT: Final[Path] = next(ML_EXPERIMENTS_DATA_DIR.glob("00787-*"))
INPUTS: Final[Path] = ROOT / "inputs"
FRAMES: Final[Path] = ROOT / "frames"
E633: Final[Path] = next(ML_EXPERIMENTS_DATA_DIR.glob("00633-*"))
E774_WORK: Final[Path] = next(ML_EXPERIMENTS_DATA_DIR.glob("00774-*")) / "work"
E607_WORK: Final[Path] = next(ML_EXPERIMENTS_DATA_DIR.glob("00607-*")) / "work"
FIRST_NEW_RUN: Final[datetime] = datetime(2026, 11, 1, tzinfo=UTC)
LAST_RUN: Final[datetime] = datetime(2026, 12, 7, tzinfo=UTC)
GRID_END: Final[datetime] = datetime(2026, 12, 31, 23, 30, tzinfo=UTC)
NODES: Final[tuple[str, ...]] = ("D13", "D17", "D1", "D6")
GSP_SITES: Final[tuple[str, ...]] = ("D1", "D6")
TEST_FIRST_ORIGIN: Final[datetime] = datetime(2026, 12, 1, 9, tzinfo=UTC)
TEST_LAST_ORIGIN: Final[datetime] = datetime(2026, 12, 7, 9, tzinfo=UTC)
OBSERVED: Final[Path] = E774_WORK / "observed.parquet"
"""The observed-power grid to 2026-12-08 02:00, rebuilt from the cleaned table with series 28 right-signed."""
ERA5: Final[Path] = E774_WORK / "era5_features.parquet"
CAMS: Final[Path] = ROOT / "work" / "cams_demand_points_extended.parquet"
"""Experiment 774's extended table plus this experiment's top-up to 2026-12-08 00:00 (`cams`)."""
SERIES_COLUMNS: Final[list[str]] = ["time_series_id", "h3_res_5", "latitude", "longitude"]


def cams() -> None:
    """Concatenate experiment 774's extended CAMS table and this experiment's top-up (2026-12-03 01:00 on)."""
    old = pl.read_parquet(E774_WORK / "cams_demand_points_extended.parquet")
    new = pl.read_parquet(ROOT / "work" / "cams_demand_points_2026-12-03_2026-12-07.parquet")
    assert new.columns == old.columns, (new.columns, old.columns)
    assert new["time"].min() > old["time"].max(), (new["time"].min(), old["time"].max())  # ty: ignore[unsupported-operator]
    both = pl.concat([old, new]).sort("site", "time")
    assert both.select(pl.struct("site", "time").is_duplicated().any()).item() is False
    per_site = both.group_by("site").agg(pl.col("time").max().alias("last"), pl.len().alias("n"))
    assert per_site["last"].n_unique() == 1, per_site
    both.write_parquet(CAMS)
    print("CAMS rows", both.height, "sites", both["site"].n_unique(), "last", both["time"].max())


def new_runs() -> list[datetime]:
    """Return the daily 00:00 UTC runs 2026-11-01 to 2026-12-07."""
    return [FIRST_NEW_RUN + timedelta(days=i) for i in range((LAST_RUN - FIRST_NEW_RUN).days + 1)]


def redirect() -> None:
    """Point experiment 87's loaders at this experiment's observed power, ERA5 table, and grid."""
    import e00087_common as common  # ty: ignore[import-not-found]

    common.GRID_END = GRID_END
    common.ERA5_PATH = ERA5
    common.OBSERVED_PATH = OBSERVED


# --- frames -------------------------------------------------------------------------------------


def build_frame(*, run: datetime) -> str:
    import e00048_build_frames as bf  # ty: ignore[import-not-found]
    import e00087_common as common  # ty: ignore[import-not-found]

    target = FRAMES / f"init={run:%Y-%m-%d}.parquet"
    if target.exists():
        return f"{run:%Y-%m-%d}: exists"
    started = time.monotonic()
    series = common.series_table().filter(pl.col("site").is_in(NODES))
    assert series.height == 4, series
    rows, _ = bf._half_hourly_rows(run=run, targets=series.select(SERIES_COLUMNS))
    local = pl.col("valid_time").dt.convert_time_zone("Europe/London")
    frame = rows.with_columns(
        hour_local=local.dt.hour().cast(pl.Float64) + local.dt.minute().cast(pl.Float64) / 60.0,
        day_of_week_local=local.dt.weekday().cast(pl.Float64),
    ).select(
        *bf.RUN_KEY_COLUMNS, *bf.DEMAND_WEATHER, "hour_local", "day_of_week_local", "lead_hours"
    )
    frame = frame.sort("time_series_id", "valid_time", "ensemble_member")
    assert frame["ensemble_member"].n_unique() == 51, (run, frame["ensemble_member"].n_unique())
    assert frame["time_series_id"].n_unique() == 4, run
    assert frame["power_fcst_init_time"].unique().to_list() == [run + common.PUBLICATION_DELAY], run
    common.atomic_write(frame=frame, target=target)
    return f"{run:%Y-%m-%d}: {frame.height:,} rows, {time.monotonic() - started:.0f} s"


def frames(*, workers: int) -> None:
    FRAMES.mkdir(parents=True, exist_ok=True)
    os.environ["POLARS_MAX_THREADS"] = "1"
    todo = new_runs()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, f in enumerate([pool.submit(build_frame, run=r) for r in todo], 1):
            print(f"[{i}/{len(todo)}] {f.result()}", flush=True)


# --- summaries ----------------------------------------------------------------------------------


def summaries() -> None:
    import e00087_common as common  # ty: ignore[import-not-found]
    import e00633_nodes as n633  # ty: ignore[import-not-found]

    out = INPUTS / "ens_summary_nodes"
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted((E633 / "inputs" / "ens_summary_nodes").glob("init=*.parquet")):
        link = out / p.name
        if not link.exists():
            link.symlink_to(p.resolve())
    for run in new_runs():
        target = out / f"init={run:%Y-%m-%d}.parquet"
        if target.exists():
            continue
        frame = pl.read_parquet(FRAMES / f"init={run:%Y-%m-%d}.parquet")
        common.atomic_write(frame=n633.summarise_run(frame=frame), target=target)
    files = sorted(out.glob("init=*.parquet"))
    days = [datetime.strptime(f.stem.removeprefix("init="), "%Y-%m-%d").date() for f in files]  # noqa: DTZ007
    gaps = [(a, b) for a, b in itertools.pairwise(days) if (b - a).days != 1]
    print("node summaries:", len(files), "files, from", days[0], "to", days[-1], "gaps", gaps)
    assert days[-1] == LAST_RUN.date(), days[-1]
    assert not gaps, gaps


# --- tables -------------------------------------------------------------------------------------


def _setup_tables() -> None:
    import e00418_prep as prep418  # ty: ignore[import-not-found]
    import e00437_features as f437  # ty: ignore[import-not-found]
    import e00622_b1 as b1  # ty: ignore[import-not-found]

    redirect()
    b1.install_for_build()
    b1.p415.NODE_SUMMARY_DIR = INPUTS / "ens_summary_nodes"
    b1.prep.SUMMARY_DIR = b1.p415.NODE_SUMMARY_DIR
    f437.common.GRID_END = GRID_END
    prep418.CAMS_PATH = CAMS
    f437.TRAILING_DIR = INPUTS / "trailing437_nodes"


def tables() -> None:
    import e00437_features as f437  # ty: ignore[import-not-found]

    _setup_tables()
    out = INPUTS / "trailing437_nodes"
    out.mkdir(parents=True, exist_ok=True)
    local_date = f437.local_date_codes()
    daily = {"school": f437.school_columns(), "national": f437.national_daily()}
    for row in f437.prep.primaries().iter_rows(named=True):
        target = f437.table_path(site=row["site"])
        if target.exists():
            continue
        table = f437.site_table(row=row, local_date=local_date, daily=daily)
        bad = {
            c: int(table[c].null_count() + table[c].is_nan().sum())
            for c in f437.BUNDLES["T"] + f437.BUNDLES["S"]
        }
        assert not any(bad.values()), (row["site"], bad)
        table.write_parquet(target)
        print(row["site"], table.height, "rows, last origin", table["origin_us"].max(), flush=True)


def check_tables() -> None:
    import e00437_features as f437  # ty: ignore[import-not-found]

    _setup_tables()
    cols = [*f437.INPUT_COLUMNS, *f437.DIAGNOSTIC_COLUMNS]
    worst_all = 0.0
    for row in f437.prep.primaries().iter_rows(named=True):
        old = pl.read_parquet(
            E633 / "inputs" / "trailing437_nodes" / f"{row['site']}.parquet"
        ).sort("origin_us", "valid_us")
        new = pl.read_parquet(INPUTS / "trailing437_nodes" / f"{row['site']}.parquet")
        j = old.join(new, on=["origin_us", "valid_us"], suffix="_n")
        assert j.height == old.height, (row["site"], old.height - j.height)
        worst = {}
        for c in cols:
            a, b = j[c].to_numpy().astype(np.float64), j[c + "_n"].to_numpy().astype(np.float64)
            worst[c] = 0.0 if ((a == b) | (np.isnan(a) & np.isnan(b))).all() else float("inf")
        bad = [c for c, v in worst.items() if v != 0.0]
        print(
            row["site"], "stored", old.height, "rebuilt", new.height, "new", new.height - old.height,
            "columns that differ:", bad, "last origin", new["origin_us"].max(), flush=True,
        )  # fmt: skip
        worst_all = max(worst_all, *worst.values())
    print("MAX DIFF on stored keys:", worst_all)


# --- raw matrices -------------------------------------------------------------------------------


def _site_rows(*, site: str, first_origin: datetime, finite_power: bool) -> dict[str, np.ndarray]:
    """Return one node's rows for the runs with origin from `first_origin` (a copy of experiment 633's `build_site`)."""
    import e00087_common as common  # ty: ignore[import-not-found]
    import e00087_fit_demand as fd  # ty: ignore[import-not-found]
    import e00397_prep as prep  # ty: ignore[import-not-found]

    redirect()
    series, arrays = fd._series_and_arrays()
    row = next(r for r in series.iter_rows(named=True) if r["site"] == site)
    summary = (
        pl.scan_parquet(INPUTS / "ens_summary_nodes" / "init=*.parquet")
        .filter(pl.col("time_series_id") == row["time_series_id"])
        .filter(pl.col("power_fcst_init_time") >= first_origin)
        .collect()
    )
    idx = np.asarray(common.grid_index(times=summary["valid_time"]))
    power = common.take(values=arrays[site].power, index=idx) * row["effective_capacity_mw"]
    rows = summary.with_columns(power=pl.Series(power).cast(pl.Float32))
    keep = pl.col("valid_time") > pl.col("power_fcst_init_time")
    if finite_power:
        keep &= pl.col("power").is_finite()
    rows = rows.filter(keep)
    rows = common.with_derived(frame=rows, latitude=row["latitude"], longitude=row["longitude"])
    rows = rows.with_columns(
        lead_hours=(pl.col("valid_time") - pl.col("power_fcst_init_time")).dt.total_minutes() / 60.0
    )
    rows = fd.add_lags(frame=rows, power=arrays[site].power, a7=False)
    rows = rows.with_columns(capacity=pl.lit(float(row["effective_capacity_mw"])))
    return {
        "x": prep.feature_matrix(frame=rows, scheme="summary"),
        "y": (rows["power"] / rows["capacity"]).to_numpy().astype(np.float32),
        "valid": rows["valid_time"].dt.epoch("us").to_numpy(),
        "origin": rows["power_fcst_init_time"].dt.epoch("us").to_numpy(),
        "lead": rows["lead_hours"].to_numpy().astype(np.float32),
    }


def _save(*, data: dict[str, np.ndarray], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp.npz")
    np.savez(tmp, **data)  # ty: ignore[invalid-argument-type]
    tmp.rename(target)


def raw() -> None:
    """Experiment 633's training matrix plus the rows of the runs after 2026-10-31."""
    for site in GSP_SITES:
        target = INPUTS / "raw" / "summary" / f"{site}.npz"
        if target.exists():
            continue
        old = np.load(E633 / "inputs" / "raw" / "summary" / f"{site}.npz")
        last = int(old["origin"].max())
        new = _site_rows(site=site, first_origin=FIRST_NEW_RUN.replace(hour=9), finite_power=True)
        after = new["origin"] > last
        data = {k: np.concatenate([old[k], new[k][after]]) for k in new}
        assert (np.diff(np.unique(data["origin"])) > 0).all()
        _save(data=data, target=target)
        print("raw", site, len(old["y"]), "->", len(data["y"]), "rows", flush=True)


def raw_test() -> None:
    """Every half-hour of the origins 2026-12-01 to 2026-12-07 at D1 and D6, observed or not."""
    for site in GSP_SITES:
        target = ROOT / "arm_R" / "inputs" / "raw_test" / "summary" / f"{site}.npz"
        if target.exists():
            continue
        data = _site_rows(site=site, first_origin=TEST_FIRST_ORIGIN, finite_power=False)
        keep = data["origin"] <= int(TEST_LAST_ORIGIN.timestamp() * 1e6)
        data = {k: v[keep] for k, v in data.items()}
        n_origins = len(np.unique(data["origin"]))
        assert n_origins == 7, n_origins
        _save(data=data, target=target)
        print("raw_test", site, len(data["y"]), "rows,", n_origins, "origins", flush=True)


def check_observed() -> None:
    mine = next(ML_EXPERIMENTS_DATA_DIR.glob("00740-*")) / "arm_R" / "inputs" / "observed.parquet"
    keep = pl.col("time_series_id").is_in([27, 28])
    a = pl.read_parquet(OBSERVED).filter(keep)
    b = pl.read_parquet(mine).filter(keep)
    cols = ["power", "power_lag_24h", "power_lag_48h", "power_lag_168h", "power_lag_336h"]
    j = a.join(b, on=["time_series_id", "valid_time"], suffix="_740")
    print("shared keys:", j.height, "of", a.height, "(774) and", b.height, "(740 arm R)")
    for c in cols:
        d = (j[c].fill_null(1e9) - j[c + "_740"].fill_null(1e9)).abs().max()
        print(c, "largest difference", d)
    print(
        "series 28 mean power, 774 / 740:",
        a.filter(pl.col("time_series_id") == 28)["power"].mean(),
        b.filter(pl.col("time_series_id") == 28)["power"].mean(),
    )
    print("last valid time 774:", a["valid_time"].max(), "740:", b["valid_time"].max())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "frames",
            "cams",
            "summaries",
            "tables",
            "check-tables",
            "raw",
            "raw-test",
            "check-observed",
        ),
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    match args.command:
        case "frames":
            frames(workers=args.workers)
        case "cams":
            cams()
        case "summaries":
            summaries()
        case "tables":
            tables()
        case "check-tables":
            check_tables()
        case "raw":
            raw()
        case "raw-test":
            raw_test()
        case "check-observed":
            check_observed()
    _ = sys


if __name__ == "__main__":
    main()
