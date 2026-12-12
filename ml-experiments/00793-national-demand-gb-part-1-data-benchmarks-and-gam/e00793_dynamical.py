"""Experiment 793: when each ECMWF ENS run reached Dynamical's store, and the 925 hPa download.

The production ENS table is filled from Dynamical's Icechunk copy of the ECMWF ENS, so a run could
be read at an origin only once Dynamical had committed it. `commit-times` walks the store's
history: a run's `committed_at` is the time of the "Update at" commit that completed the daily
update which first added the run (`run_commit_times`). The history holds only the store's recent
daily updates, so a run with no commit time, or first seen more than `BACKFILL_LAG` after its
initialisation, is given `available_at` = its initialisation plus `ens_publication_delay_hours`,
and its `source` says so.
`available_run` then picks, for an origin, the newest run at or before the permitted run that had
been committed by the origin; on a day whose run was committed late, or a day with no run, the
previous run is read. Availability is Dynamical's commit time, not production's own ingest time,
which is set deliberately late. The 09:00 UTC origin is therefore feasible in production when
production ingests each run by about 09:00 UTC, with the same fall-back to the previous run.

`measure` downloads one run's 925 hPa temperature over the Great Britain box into a scratch
folder and prints the transfer and the stored size, for the download plan. `fetch` downloads every
run of the production table, one Zarr store per run under `T925_DIR`, stops at the plan's caps
(100 GB transferred, 10 GB stored), and refuses to start until the download review's verdict file
exists. Each store holds leads 0 to 72 hours, rounded to 13 significand bits.

```bash
.venv/bin/python ml-experiments/<this folder>/e00793_dynamical.py commit-times
.venv/bin/python ml-experiments/<this folder>/e00793_dynamical.py measure
```
"""

import argparse
import json
import shutil
import time as clock
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import icechunk
import numpy as np
import polars as pl
import xarray as xr
import zarr
from delta_store.nwp import NWP_SIGNIFICAND_BITS
from delta_store.precision import round_to_significand_bits
from e00793_ens import run_files
from e00793_settings import (
    EXPERIMENT_DIR,
    GB_793,
    PRODUCTION_ENS_TABLE,
    T925_DIR,
    T925_VARIABLE,
    GbOrigin,
)

BUCKET: Final[str] = "dynamical-ecmwf-ifs-ens"
PREFIX: Final[str] = "ecmwf-ifs-ens-forecast-15-day-0-25-degree/v0.1.0.icechunk"
REGION: Final[str] = "us-west-2"
EXPAND_PREFIX: Final[str] = "Expand dataset"
COMPLETE_PREFIX: Final[str] = "Update at"
BACKFILL_LAG: Final[timedelta] = timedelta(days=7)
"""A run whose first "Update" snapshot is later than this after its init was already in the store
when the history began (or was backfilled), so its commit time says nothing about publication."""
GB_BOX: Final[dict[str, tuple[float, float]]] = {
    "latitude": (49.5, 61.5),
    "longitude": (-8.75, 2.25),
}
"""The Great Britain box of the download, degrees; every H3 cell of the 14 groups lies inside."""
MAX_LEAD: Final[timedelta] = timedelta(hours=GB_793.ens_max_lead_hours)
TRANSFER_CAP_BYTES: Final[float] = 100e9
STORED_CAP_BYTES: Final[float] = 10e9
COMMIT_TIMES: Final[Path] = EXPERIMENT_DIR / "tables" / "ens_commit_times.parquet"
DOWNLOAD_VERDICT: Final[Path] = EXPERIMENT_DIR / "review" / "t925_download_review.md"
MEASUREMENT: Final[Path] = EXPERIMENT_DIR / "review" / "t925_measurement.json"
SCRATCH_DIR: Final[Path] = Path(__file__).resolve().parents[2] / ".claude" / "scratch" / "e00793"


def open_repository() -> icechunk.Repository:
    """Open Dynamical's ECMWF ENS store anonymously, read-only."""
    storage = icechunk.s3_storage(bucket=BUCKET, prefix=PREFIX, region=REGION, anonymous=True)
    return icechunk.Repository.open(storage)


def run_commit_times(*, repository: icechunk.Repository) -> pl.DataFrame:
    """Return when each run was completed in Dynamical's store.

    Each daily update appends a run with an "Expand dataset" commit, writes it in many "Update
    worker" commits, and completes it with one "Update at" commit. A run's `committed_at` is the
    time of the first "Update at" commit after the expansion that added it.

    Args:
        repository: The open store.

    Returns:
        Columns `init_time` and `committed_at` (naive UTC), one row per run the history covers.
    """
    snapshots = sorted(repository.ancestry(branch="main"), key=lambda snapshot: snapshot.written_at)
    seen: dict[datetime, datetime] = {}
    pending: datetime | None = None
    for snapshot in snapshots:
        if snapshot.message.startswith(EXPAND_PREFIX):
            inits = zarr.open_array(
                repository.readonly_session(snapshot_id=snapshot.id).store,
                path="init_time",
                mode="r",
            )
            seconds = int(np.asarray(inits[-1]))
            pending = datetime.fromtimestamp(seconds, tz=UTC).replace(tzinfo=None)
        elif snapshot.message.startswith(COMPLETE_PREFIX) and pending is not None:
            seen.setdefault(pending, snapshot.written_at.astimezone(UTC).replace(tzinfo=None))
            pending = None
    return pl.DataFrame(
        {"init_time": list(seen), "committed_at": list(seen.values())},
        schema={"init_time": pl.Datetime("us"), "committed_at": pl.Datetime("us")},
    ).sort("init_time")


def availability(*, runs: list[datetime], commits: pl.DataFrame, delay_hours: int) -> pl.DataFrame:
    """Return when each run became readable: its commit time, else its init plus the delay.

    Args:
        runs: The production table's runs.
        commits: The output of `run_commit_times`.
        delay_hours: The delay given to a run older than the store's history.

    Returns:
        Columns `init_time`, `available_at`, and `source` (`dynamical_history` or
        `init_plus_delay`).
    """
    frame = pl.DataFrame({"init_time": runs}, schema={"init_time": pl.Datetime("us")})
    joined = frame.join(commits, on="init_time", how="left")
    # A run first seen more than `BACKFILL_LAG` after its init was backfilled, not published live.
    tracked = pl.col("committed_at").is_not_null() & (
        pl.col("committed_at") - pl.col("init_time") <= BACKFILL_LAG
    )
    return joined.select(
        "init_time",
        available_at=pl.when(tracked)
        .then(pl.col("committed_at"))
        .otherwise(pl.col("init_time") + pl.duration(hours=delay_hours)),
        source=pl.when(tracked)
        .then(pl.lit("dynamical_history"))
        .otherwise(pl.lit("init_plus_delay")),
    ).sort("init_time")


def permitted_run(*, origin_time: datetime, origin: GbOrigin) -> datetime:
    """Return the newest 00:00 UTC run an origin may read: `ens_run_days_before` the target day.

    Args:
        origin_time: The origin, on the day before the target day.
        origin: The origin's settings.

    Returns:
        The permitted run.
    """
    target_day = origin_time.date() + timedelta(days=1)
    return datetime.combine(
        target_day - timedelta(days=origin.ens_run_days_before), datetime.min.time()
    )


def available_run(
    *, available: pl.DataFrame, permitted: datetime, origin_time: datetime
) -> tuple[datetime | None, datetime | None]:
    """Return the newest run at or before `permitted` that was readable by the origin.

    Args:
        available: The output of `availability`.
        permitted: The permitted run.
        origin_time: The origin.

    Returns:
        The run and its `available_at`, or two Nones if no run qualifies.
    """
    rows = (
        available.filter(
            (pl.col("init_time") <= permitted) & (pl.col("available_at") <= origin_time)
        )
        .sort("init_time")
        .tail(1)
    )
    if rows.is_empty():
        return None, None
    return rows["init_time"].item(), rows["available_at"].item()


def production_runs(*, table: Path = PRODUCTION_ENS_TABLE) -> list[datetime]:
    """Return every ENS run in the production table, from the Delta log's file list.

    Args:
        table: The production `nwp` table.

    Returns:
        The runs, sorted.
    """
    return sorted(run_files(table=table))


# ---------------------------------------------------------------------------------------------
# 925 hPa download
# ---------------------------------------------------------------------------------------------


def _received_bytes() -> int:
    """Return the bytes received on every network interface of the machine since boot."""
    total = 0
    for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
        name, counters = line.split(":", 1)
        if name.strip() != "lo":
            total += int(counters.split()[0])
    return total


def run_subset(*, dataset: xr.Dataset, run: datetime) -> xr.DataArray:
    """Return one run's 925 hPa temperature over the box, leads 0 to 72 hours.

    Args:
        dataset: The store's dataset.
        run: The run.

    Returns:
        The subset, still lazy.
    """
    variable = dataset[T925_VARIABLE].sel(init_time=np.datetime64(run, "ns"))
    latitude = variable["latitude"].to_numpy()
    low, high = GB_BOX["latitude"]
    lat_slice = slice(high, low) if latitude[0] > latitude[-1] else slice(low, high)
    lon_low, lon_high = GB_BOX["longitude"]
    lead = variable["lead_time"].to_numpy()
    keep = lead <= np.timedelta64(MAX_LEAD)
    return variable.sel(latitude=lat_slice, longitude=slice(lon_low, lon_high)).isel(
        lead_time=np.flatnonzero(keep)
    )


def write_run(*, subset: xr.DataArray, path: Path) -> int:
    """Round, compress, and write one run's subset atomically; return the stored bytes.

    Args:
        subset: The loaded subset.
        path: The run's Zarr store.

    Returns:
        The stored bytes.
    """
    values = subset.to_numpy().astype(np.float32)
    rounded = (
        pl.Series(values.ravel())
        .to_frame("v")
        .select(round_to_significand_bits(pl.col("v"), keep_bits=NWP_SIGNIFICAND_BITS))["v"]
        .to_numpy()
    )
    data = subset.copy(data=rounded.reshape(values.shape).astype(np.float32))
    # The source's chunk and shard layout spans the whole globe and does not fit the subset.
    data.encoding = {}
    for name in data.coords:
        data[name].encoding = {}
    partial_path = path.with_name(path.name + ".partial")
    shutil.rmtree(partial_path, ignore_errors=True)
    data.to_dataset(name=T925_VARIABLE).to_zarr(partial_path, mode="w", consolidated=True)
    partial_path.rename(path)
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def measure(*, run: datetime) -> dict[str, Any]:
    """Download one run into a scratch folder and record the transfer and the stored size.

    Args:
        run: The run.

    Returns:
        The measurement.
    """
    repository = open_repository()
    session = repository.readonly_session(branch="main")
    dataset = xr.open_zarr(session.store, consolidated=False)
    received, started = _received_bytes(), clock.monotonic()
    subset = run_subset(dataset=dataset, run=run).load()
    transferred = _received_bytes() - received
    scratch = SCRATCH_DIR / "t925_measure"
    scratch.mkdir(parents=True, exist_ok=True)
    stored = write_run(subset=subset, path=scratch / f"{run:%Y%m%dT%H}.zarr")
    runs = production_runs()
    result = {
        "run": run.isoformat(),
        "dims": dict(subset.sizes),
        "encoding_chunks": dataset[T925_VARIABLE].encoding.get("chunks"),
        "seconds": clock.monotonic() - started,
        "machine_received_bytes": transferred,
        "stored_bytes": stored,
        "min_c": float(subset.min()),
        "max_c": float(subset.max()),
        "nan_count": int(subset.isnull().sum()),
        "production_runs": len(runs),
        "projected_transfer_gb": transferred * len(runs) / 1e9,
        "projected_stored_gb": stored * len(runs) / 1e9,
    }
    MEASUREMENT.parent.mkdir(parents=True, exist_ok=True)
    MEASUREMENT.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def fetch(*, runs: list[datetime]) -> None:
    """Download every run not yet on disk, stopping at the plan's caps.

    Args:
        runs: The runs.

    Raises:
        RuntimeError: If the download review's verdict is missing or does not pass, or a cap is
            reached.
    """
    if not DOWNLOAD_VERDICT.exists() or not DOWNLOAD_VERDICT.read_text().rstrip().endswith("PASS"):
        msg = f"the download review's verdict {DOWNLOAD_VERDICT} is missing or does not pass"
        raise RuntimeError(msg)
    T925_DIR.mkdir(parents=True, exist_ok=True)
    repository = open_repository()
    dataset = xr.open_zarr(repository.readonly_session(branch="main").store, consolidated=False)
    available = set(dataset["init_time"].to_numpy().astype("datetime64[us]").tolist())
    stored = sum(item.stat().st_size for item in T925_DIR.rglob("*") if item.is_file())
    transferred = 0
    for run in runs:
        path = T925_DIR / f"{run:%Y%m%dT%H}.zarr"
        if path.exists() or run not in available:
            continue
        before = _received_bytes()
        subset = run_subset(dataset=dataset, run=run).load()
        transferred += _received_bytes() - before
        stored += write_run(subset=subset, path=path)
        print(
            f"{run:%Y-%m-%d}: {transferred / 1e9:.2f} GB in, {stored / 1e9:.2f} GB stored",
            flush=True,
        )
        if transferred > TRANSFER_CAP_BYTES or stored > STORED_CAP_BYTES:
            msg = f"a cap is reached: {transferred / 1e9:.1f} GB in, {stored / 1e9:.1f} GB stored"
            raise RuntimeError(msg)
    on_disk = sorted(path.stem for path in T925_DIR.glob("*.zarr"))
    (T925_DIR / "lineage.json").write_text(
        json.dumps(
            {
                "source_address": f"s3://{BUCKET}/{PREFIX}",
                "variable": T925_VARIABLE,
                "box_degrees": GB_BOX,
                "leads_hours": [0, GB_793.ens_max_lead_hours],
                "units": "degrees Celsius, as Dynamical stores it",
                "rounding": f"{NWP_SIGNIFICAND_BITS} significand bits",
                "runs": len(on_disk),
                "first_run": on_disk[0] if on_disk else None,
                "last_run": on_disk[-1] if on_disk else None,
                "licence": "ECMWF open data, CC BY 4.0, via Dynamical.org",
                "script": "e00793_dynamical.py fetch",
            },
            indent=2,
        )
    )


def main() -> None:
    """Run one sub-command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["commit-times", "measure", "fetch"])
    parser.add_argument("--run", type=datetime.fromisoformat, default="2026-01-15")
    args = parser.parse_args()
    if args.command == "commit-times":
        commits = run_commit_times(repository=open_repository())
        table = availability(
            runs=production_runs(),
            commits=commits,
            delay_hours=GB_793.ens_publication_delay_hours,
        )
        COMMIT_TIMES.parent.mkdir(parents=True, exist_ok=True)
        table.write_parquet(COMMIT_TIMES)
        tracked = table.filter(pl.col("source") == "dynamical_history")
        lag = (tracked["available_at"] - tracked["init_time"]).dt.total_minutes() / 60
        print(
            f"{table.height} runs; {tracked.height} with a commit time; hours from init to "
            f"commit: median {lag.median()}, 10th percentile {lag.quantile(0.1)}, 90th "
            f"{lag.quantile(0.9)}, max {lag.max()}; runs committed after 09:00 UTC on their init "
            f"day {int((lag > 9).sum())}, after 12:00 UTC {int((lag > 12).sum())}."
        )
    elif args.command == "measure":
        measure(run=args.run)
    else:
        fetch(runs=production_runs())


if __name__ == "__main__":
    main()
