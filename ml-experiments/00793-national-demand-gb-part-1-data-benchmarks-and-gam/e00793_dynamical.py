"""Experiment 793: when each ECMWF ENS run reached Dynamical's store, and the 925 hPa download.

The production ENS table is filled from Dynamical's Icechunk copy of the ECMWF ENS, so a run could
be read at an origin only once Dynamical had committed it. `commit-times` walks the store's
history: a run's `committed_at` is the time of the first "Update at" commit after the "Expand
dataset" commit that added the run (`commit_times_from_history`). Several expansions can come
before one completion: on a run of days whose updates failed, every run those expansions added is
given the completion that finally followed.

The history covers only the store's recent daily updates. Of the 2,249 runs in the production
table, only 88 have a commit time (the runs of 16 September to 12 December 2026); every older run,
including every run of the development window, is given `available_at` = its initialisation plus
`ens_publication_delay_hours` (9 hours), and its `source` says so. That assumption may favour the
forecasts on development days. In the 88 days the history covers, 73 runs were committed between
8.2 and 8.7 hours after initialisation, but the store stopped updating from 3 to 16 November
2026: the 15 runs of 3 to 17 November were committed together at 15:08 UTC on 17 November, so on
those days no run of the day was readable at any origin. Every older run is assumed on time.

`available_run` then picks, for an origin, the newest run at or before the permitted run that had
been committed by the origin; on a day whose run was committed late, or a day with no run, the
previous run is read. Availability is Dynamical's commit time, not production's own ingest time,
which is set deliberately late. The 09:00 UTC origin is therefore feasible in production when
production ingests each run by about 09:00 UTC, with the same fall-back to the previous run.

`measure` downloads one run's 925 hPa temperature over the Great Britain box into a scratch
folder and prints the transfer and the stored size, for the download plan. `fetch` downloads every
run of the production table, one Zarr store per run under `T925_DIR`, stops at the plan's caps
(100 GB transferred, 10 GB stored), and refuses to start until the download review's verdict file
exists. Each run is validated before it is written (`validate_run`: the box's shape, leads 0 to 72
hours every 3 hours, no NaN, every value between -60 and 45 °C), and a run that fails stops the
fetch with the run named. A production run absent from Dynamical's store is skipped, counted, and
listed in the lineage note. `--workers` (1 to 3, default 1) downloads that many runs at once; the
caps and the transfer ledger are updated under one lock, and a run whose store is already on disk
is skipped, so a resumed fetch starts where the last one stopped.

The transfer counted against the cap is this process's own: the compressed bytes of every inner
chunk a run's subset reads, plus the shard indexes, from the sharding codec's index
(`requested_bytes`). The running total is saved to `transfer.json` beside the stores after every
run, so a resumed fetch starts from the total so far. Each store holds leads 0 to 72 hours, rounded
to 13 significand bits.

```bash
.venv/bin/python ml-experiments/<this folder>/e00793_dynamical.py commit-times
.venv/bin/python ml-experiments/<this folder>/e00793_dynamical.py measure
```
"""

import argparse
import json
import shutil
import threading
import time as clock
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from lineage import write_readme
from zarr.abc.store import SuffixByteRequest
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync

BUCKET: Final[str] = "dynamical-ecmwf-ifs-ens"
PREFIX: Final[str] = "ecmwf-ifs-ens-forecast-15-day-0-25-degree/v0.1.0.icechunk"
REGION: Final[str] = "us-west-2"
EXPAND_PREFIX: Final[str] = "Expand dataset"
COMPLETE_PREFIX: Final[str] = "Update at"
GB_BOX: Final[dict[str, tuple[float, float]]] = {
    "latitude": (49.5, 61.5),
    "longitude": (-8.75, 2.25),
}
"""The Great Britain box of the download, degrees; every H3 cell of the 14 groups lies inside."""
MAX_LEAD: Final[timedelta] = timedelta(hours=GB_793.ens_max_lead_hours)
TRANSFER_CAP_BYTES: Final[float] = 100e9
STORED_CAP_BYTES: Final[float] = 10e9
MAX_WORKERS: Final[int] = 3
"""The most runs `fetch` downloads at once."""
TRANSFER_LEDGER: Final[Path] = T925_DIR / "transfer.json"
INDEX_ENTRY_BYTES: Final[int] = 16
"""Each inner chunk's entry in a shard index: a little-endian uint64 offset and a uint64 length."""
INDEX_CHECKSUM_BYTES: Final[int] = 4
COMMIT_TIMES: Final[Path] = EXPERIMENT_DIR / "tables" / "ens_commit_times.parquet"
DOWNLOAD_VERDICT: Final[Path] = EXPERIMENT_DIR / "review" / "t925_download_review.md"
MEASUREMENT: Final[Path] = EXPERIMENT_DIR / "review" / "t925_measurement.json"
SCRATCH_DIR: Final[Path] = Path(__file__).resolve().parents[2] / ".claude" / "scratch" / "e00793"
EXPECTED_SIZES: Final[dict[str, int]] = {
    "lead_time": 25,
    "ensemble_member": 51,
    "latitude": 49,
    "longitude": 45,
}
"""The shape of one run's box: leads 0 to 72 hours every 3 hours, 51 members, 49 by 45 cells."""
LEAD_STEP_HOURS: Final[int] = 3
VALUE_RANGE_C: Final[tuple[float, float]] = (-60.0, 45.0)
LICENCE: Final[str] = "CC-BY-4.0 (https://spdx.org/licenses/CC-BY-4.0)"
ATTRIBUTION: Final[str] = (
    "ECMWF IFS ENS forecast data processed by dynamical.org from ECMWF Open Data."
)
"""The store's own `attribution` attribute, quoted."""


def open_repository() -> icechunk.Repository:
    """Open Dynamical's ECMWF ENS store anonymously, read-only."""
    storage = icechunk.s3_storage(bucket=BUCKET, prefix=PREFIX, region=REGION, anonymous=True)
    return icechunk.Repository.open(storage)


HistoryEvent = tuple[str, datetime, list[datetime] | None]
"""One snapshot: its message, its write time (naive UTC), and, for an expansion, every init."""


def commit_times_from_history(*, events: Iterable[HistoryEvent]) -> pl.DataFrame:
    """Return each run's completion time from the store's snapshots, oldest first.

    Each daily update appends a run with an "Expand dataset" commit, writes it in "Update worker"
    commits, and completes it with an "Update at" commit. Every run added by an expansion waits
    for the next completion; several expansions can come before one completion, and every run
    they added gets that completion's time. One expansion can also add several runs at once after
    an outage (on 17 November 2026 one expansion added the runs of 3 to 17 November), and each
    gets the completion that followed. The runs already in the store at the first expansion are
    the store's history before the walk and get no commit time. A run added behind the newest run
    already in the store is a backfill (on 2 November 2026 the store re-added its whole archive)
    and gets no commit time either.

    Args:
        events: The snapshots in write order.

    Returns:
        Columns `init_time` and `committed_at` (naive UTC), one row per run that has one.
    """
    known: set[datetime] | None = None
    pending: list[datetime] = []
    seen: dict[datetime, datetime] = {}
    for message, written_at, inits in events:
        if message.startswith(EXPAND_PREFIX) and inits is not None:
            if known is None:
                known = set(inits[:-1])
            newest = max(known, default=None)
            added = [init for init in inits if init not in known]
            known.update(added)
            pending.extend(init for init in added if newest is None or init > newest)
        elif message.startswith(COMPLETE_PREFIX):
            for init in pending:
                seen.setdefault(init, written_at)
            pending = []
    return pl.DataFrame(
        {"init_time": list(seen), "committed_at": list(seen.values())},
        schema={"init_time": pl.Datetime("us"), "committed_at": pl.Datetime("us")},
    ).sort("init_time")


def run_commit_times(*, repository: icechunk.Repository) -> pl.DataFrame:
    """Return when each run was completed in Dynamical's store (`commit_times_from_history`).

    Args:
        repository: The open store.

    Returns:
        Columns `init_time` and `committed_at` (naive UTC).
    """

    def events() -> Iterable[HistoryEvent]:
        snapshots = sorted(repository.ancestry(branch="main"), key=lambda item: item.written_at)
        for snapshot in snapshots:
            written_at = snapshot.written_at.astimezone(UTC).replace(tzinfo=None)
            inits = None
            if snapshot.message.startswith(EXPAND_PREFIX):
                array = zarr.open_array(
                    repository.readonly_session(snapshot_id=snapshot.id).store,
                    path="init_time",
                    mode="r",
                )
                inits = [
                    datetime.fromtimestamp(int(seconds), tz=UTC).replace(tzinfo=None)
                    for seconds in np.asarray(array[:])
                ]
            yield snapshot.message, written_at, inits

    return commit_times_from_history(events=events())


def availability(*, runs: list[datetime], commits: pl.DataFrame, delay_hours: int) -> pl.DataFrame:
    """Return when each run became readable: its commit time, else its init plus the delay.

    The delay is an assumption for the runs older than the store's history, and it may favour the
    forecasts: the runs the history covers were sometimes later than the delay, or missing.

    Args:
        runs: The production table's runs.
        commits: The output of `run_commit_times`.
        delay_hours: The delay given to a run with no commit time.

    Returns:
        Columns `init_time`, `available_at`, and `source` (`dynamical_history` or
        `init_plus_delay`).
    """
    frame = pl.DataFrame({"init_time": runs}, schema={"init_time": pl.Datetime("us")})
    joined = frame.join(commits, on="init_time", how="left")
    tracked = pl.col("committed_at").is_not_null()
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
    """Return the bytes received on every network interface of the machine since boot.

    Only `measure` reads this, as a cross-check of `requested_bytes`; the fetch's cap does not.
    """
    total = 0
    for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
        name, counters = line.split(":", 1)
        if name.strip() != "lo":
            total += int(counters.split()[0])
    return total


def _box_slices(*, dataset: xr.Dataset) -> tuple[slice, slice]:
    """Return the integer latitude and longitude index ranges of the Great Britain box."""
    latitude = dataset["latitude"].to_numpy()
    longitude = dataset["longitude"].to_numpy()
    low, high = GB_BOX["latitude"]
    lon_low, lon_high = GB_BOX["longitude"]
    lat_index = np.flatnonzero((latitude >= low) & (latitude <= high))
    lon_index = np.flatnonzero((longitude >= lon_low) & (longitude <= lon_high))
    return (
        slice(int(lat_index.min()), int(lat_index.max()) + 1),
        slice(int(lon_index.min()), int(lon_index.max()) + 1),
    )


def touched_chunks(
    *, init_index: int, lat: slice, lon: slice, chunks: tuple[int, ...], shards: tuple[int, ...]
) -> dict[tuple[int, ...], list[int]]:
    """Return, per shard, the positions in its index of the inner chunks a run's box reads.

    The array's dimensions are (init time, lead time, member, latitude, longitude). Every lead
    and member of the run is read, because the leads kept (0 to 72 hours) lie in the first lead
    chunk and every member lies in one chunk.

    Args:
        init_index: The run's position on the init-time axis.
        lat: The latitude index range.
        lon: The longitude index range.
        chunks: The inner chunk shape.
        shards: The shard shape.

    Returns:
        The shard's grid position mapped to the C-order positions of the inner chunks read.
    """
    per_shard = [shard // chunk for shard, chunk in zip(shards, chunks, strict=True)]
    rows = range(lat.start // chunks[3], (lat.stop - 1) // chunks[3] + 1)
    columns = range(lon.start // chunks[4], (lon.stop - 1) // chunks[4] + 1)
    out: dict[tuple[int, ...], list[int]] = {}
    for row in rows:
        for column in columns:
            shard = (init_index // per_shard[0], 0, 0, row // per_shard[3], column // per_shard[4])
            position = (row % per_shard[3]) * per_shard[4] + column % per_shard[4]
            out.setdefault(shard, []).append(position)
    return out


def requested_bytes(*, session: icechunk.Session, dataset: xr.Dataset, run: datetime) -> int:
    """Return the bytes a run's subset reads from the store: its inner chunks and shard indexes.

    Each shard's index sits at the shard's end, one `INDEX_ENTRY_BYTES` entry per inner chunk
    plus a checksum; the index is read with a suffix request and the lengths of the inner chunks
    the box touches are summed. HTTP and TLS framing is not counted, and adds a few percent.

    Args:
        session: A read-only session on the store.
        dataset: The store's dataset, opened from the session.
        run: The run.

    Returns:
        The bytes.
    """
    array = zarr.open_array(session.store, path=T925_VARIABLE, mode="r")
    inits = dataset["init_time"].to_numpy().astype("datetime64[us]").tolist()
    lat, lon = _box_slices(dataset=dataset)
    chunks, shards = tuple(array.chunks), tuple(array.shards or array.chunks)
    inner = int(np.prod([shard // chunk for shard, chunk in zip(shards, chunks, strict=True)]))
    index_bytes = inner * INDEX_ENTRY_BYTES + INDEX_CHECKSUM_BYTES
    total = 0
    touched = touched_chunks(
        init_index=inits.index(run), lat=lat, lon=lon, chunks=chunks, shards=shards
    )
    for shard, positions in touched.items():
        key = f"{T925_VARIABLE}/c/" + "/".join(str(part) for part in shard)
        index = sync(
            session.store.get(
                key, prototype=default_buffer_prototype(), byte_range=SuffixByteRequest(index_bytes)
            )
        )
        if index is None:
            continue
        entries = np.frombuffer(index.to_bytes()[: inner * INDEX_ENTRY_BYTES], dtype="<u8")
        lengths = entries.reshape(inner, 2)[:, 1]
        missing = np.iinfo(np.uint64).max
        total += index_bytes + int(sum(int(lengths[p]) for p in positions if lengths[p] != missing))
    return total


def read_ledger() -> int:
    """Return the bytes transferred by every earlier fetch, from `TRANSFER_LEDGER`."""
    if not TRANSFER_LEDGER.exists():
        return 0
    return int(json.loads(TRANSFER_LEDGER.read_text())["transferred_bytes"])


def write_ledger(*, transferred: int, runs: int) -> None:
    """Save the running transfer total atomically."""
    partial = TRANSFER_LEDGER.with_suffix(".json.partial")
    partial.write_text(
        json.dumps(
            {
                "transferred_bytes": transferred,
                "runs_downloaded": runs,
                "updated_at": datetime.now(tz=UTC).isoformat(),
                "counted_as": "inner-chunk and shard-index bytes requested (requested_bytes)",
            },
            indent=2,
        )
    )
    partial.rename(TRANSFER_LEDGER)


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


def validate_run(*, subset: xr.DataArray, run: datetime) -> None:
    """Refuse a run whose box has the wrong shape or leads, a NaN, or an implausible value.

    Args:
        subset: The loaded box of one run.
        run: The run, named in the error.

    Raises:
        ValueError: If any check fails.
    """
    problems = []
    if dict(subset.sizes) != EXPECTED_SIZES:
        problems.append(f"shape {dict(subset.sizes)}, expected {EXPECTED_SIZES}")
    leads = subset["lead_time"].to_numpy().astype("timedelta64[h]").astype(int).tolist()
    expected_leads = list(range(0, GB_793.ens_max_lead_hours + 1, LEAD_STEP_HOURS))
    if leads != expected_leads:
        problems.append(f"leads {leads[:3]}...{leads[-3:]} hours, expected 0 to 72 every 3")
    values = subset.to_numpy()
    nans = int(np.isnan(values).sum())
    if nans:
        problems.append(f"{nans} NaN values")
    low, high = VALUE_RANGE_C
    if nans < values.size and (np.nanmin(values) < low or np.nanmax(values) > high):
        problems.append(f"values span {np.nanmin(values):.1f} to {np.nanmax(values):.1f} °C")
    if problems:
        msg = f"run {run:%Y-%m-%d}: " + "; ".join(problems)
        raise ValueError(msg)


def write_json_atomic(*, payload: dict[str, Any], path: Path) -> None:
    """Write a JSON file to a `.partial` name and rename it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(payload, indent=2, default=str))
    partial.rename(path)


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
    requested = requested_bytes(session=session, dataset=dataset, run=run)
    received, started = _received_bytes(), clock.monotonic()
    subset = run_subset(dataset=dataset, run=run).load()
    transferred = _received_bytes() - received
    validate_run(subset=subset, run=run)
    scratch = SCRATCH_DIR / "t925_measure"
    scratch.mkdir(parents=True, exist_ok=True)
    store = scratch / f"{run:%Y%m%dT%H}.zarr"
    shutil.rmtree(store, ignore_errors=True)  # an earlier measurement's store
    stored = write_run(subset=subset, path=store)
    runs = production_runs()
    result = {
        "run": run.isoformat(),
        "dims": dict(subset.sizes),
        "encoding_chunks": dataset[T925_VARIABLE].encoding.get("chunks"),
        "seconds": clock.monotonic() - started,
        "machine_received_bytes": transferred,
        "requested_bytes": requested,
        "stored_bytes": stored,
        "min_c": float(subset.min()),
        "max_c": float(subset.max()),
        "nan_count": int(subset.isnull().sum()),
        "production_runs": len(runs),
        "projected_transfer_gb": requested * len(runs) / 1e9,
        "projected_stored_gb": stored * len(runs) / 1e9,
    }
    write_json_atomic(payload=result | {"validated": True}, path=MEASUREMENT)
    print(json.dumps(result, indent=2))
    return result


def write_product_notes(*, missing: list[datetime], transferred: int) -> None:
    """Write the fetch's lineage note and README, both generated from what is on disk.

    Args:
        missing: The production runs absent from Dynamical's store, skipped.
        transferred: The bytes transferred so far, from the ledger.
    """
    on_disk = sorted(path.stem for path in T925_DIR.glob("*.zarr"))
    stored = sum(item.stat().st_size for item in T925_DIR.rglob("*") if item.is_file())
    write_json_atomic(
        path=T925_DIR / "lineage.json",
        payload={
            "source_address": f"s3://{BUCKET}/{PREFIX}",
            "variable": T925_VARIABLE,
            "box_degrees": GB_BOX,
            "leads_hours": [0, GB_793.ens_max_lead_hours, LEAD_STEP_HOURS],
            "units": "degrees Celsius, as Dynamical stores it",
            "rounding": f"{NWP_SIGNIFICAND_BITS} significand bits",
            "runs": len(on_disk),
            "first_run": on_disk[0] if on_disk else None,
            "last_run": on_disk[-1] if on_disk else None,
            "runs_missing_from_store_count": len(missing),
            "runs_missing_from_store": [f"{run:%Y-%m-%d}" for run in missing],
            "transferred_bytes": transferred,
            "stored_bytes": stored,
            "licence": LICENCE,
            "attribution": ATTRIBUTION,
            "validation": "every stored run passed validate_run before it was written",
            "script": f"ml-experiments/{T925_DIR.parent.name}/e00793_dynamical.py fetch",
            "written_at_utc": datetime.now(tz=UTC).isoformat(),
        },
    )
    write_readme(
        product_dir=T925_DIR,
        product_name="ECMWF IFS ENS 925 hPa temperature over Great Britain, leads 0 to 72 hours",
        source_web_page="https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/",
        script_path=f"ml-experiments/{T925_DIR.parent.name}/e00793_dynamical.py",
        columns={
            T925_VARIABLE: (
                "Air temperature at 925 hPa, °C, rounded to "
                f"{NWP_SIGNIFICAND_BITS} significand bits. One Zarr store per 00:00 UTC run, "
                f"named `YYYYMMDDTHH.zarr`; {len(on_disk)} stores, {stored / 1e9:.2f} GB."
            ),
            "lead_time": "Hours after the run's initialisation: 0 to 72 every 3 (25 values).",
            "ensemble_member": "The 51 ensemble members (0 is the control).",
            "latitude": f"Degrees north, 0.25 degree steps, {GB_BOX['latitude']} (49 values).",
            "longitude": f"Degrees east, 0.25 degree steps, {GB_BOX['longitude']} (45 values).",
        },
        missing_value_convention=(
            "None: `validate_run` refuses a run with any NaN before writing it, so every stored "
            "value is finite."
        ),
        gotchas=[
            "Dynamical stores this variable in °C, not kelvin.",
            (
                f"{len(missing)} production runs were absent from the store and skipped; "
                "`lineage.json` lists them."
            ),
            f"Attribution required: {ATTRIBUTION}",
        ],
        external_docs={"Dynamical catalogue": "https://dynamical.org/catalog/"},
        lineage_filenames=["lineage.json", "transfer.json"],
    )


class TransferTally:
    """The fetch's running transfer, stored size, and run count, shared by its workers.

    Every change happens under one lock and is saved to `TRANSFER_LEDGER` before the lock is
    released, so concurrent workers never lose an update or write the ledger at once.
    """

    def __init__(self, *, transferred: int, stored: int, downloaded: int) -> None:
        """Start from the totals on disk."""
        self.transferred = transferred
        self.stored = stored
        self.downloaded = downloaded
        self._lock = threading.Lock()

    def reserve(self, *, requested: int) -> None:
        """Check the caps and count a run's transfer before it is downloaded.

        Args:
            requested: The run's transfer, from `requested_bytes`.

        Raises:
            RuntimeError: If a cap is reached.
        """
        with self._lock:
            if self.transferred > TRANSFER_CAP_BYTES or self.stored > STORED_CAP_BYTES:
                msg = (
                    f"a cap is reached: {self.transferred / 1e9:.1f} GB in, "
                    f"{self.stored / 1e9:.1f} GB stored"
                )
                raise RuntimeError(msg)
            self.transferred += requested
            write_ledger(transferred=self.transferred, runs=self.downloaded)

    def add_run(self, *, run: datetime, stored: int) -> None:
        """Count a run written to disk."""
        with self._lock:
            self.stored += stored
            self.downloaded += 1
            write_ledger(transferred=self.transferred, runs=self.downloaded)
            print(
                f"{run:%Y-%m-%d}: {self.transferred / 1e9:.2f} GB in, "
                f"{self.stored / 1e9:.2f} GB stored",
                flush=True,
            )


def fetch(*, runs: list[datetime], workers: int = 1) -> None:
    """Download every run not yet on disk, validating each, and stopping at the plan's caps.

    Up to `workers` runs download at once. Each run is still validated and written atomically,
    and a run whose store appears on disk before its download starts is skipped.

    Args:
        runs: The runs.
        workers: Runs downloaded at once, 1 to `MAX_WORKERS`.

    Raises:
        RuntimeError: If the download review's verdict is missing or does not pass, or a cap is
            reached.
        ValueError: If `workers` is out of range, or a run fails `validate_run`.
    """
    if not DOWNLOAD_VERDICT.exists() or not DOWNLOAD_VERDICT.read_text().rstrip().endswith("PASS"):
        msg = f"the download review's verdict {DOWNLOAD_VERDICT} is missing or does not pass"
        raise RuntimeError(msg)
    if not 1 <= workers <= MAX_WORKERS:
        msg = f"--workers must be 1 to {MAX_WORKERS}, not {workers}"
        raise ValueError(msg)
    T925_DIR.mkdir(parents=True, exist_ok=True)
    repository = open_repository()
    session = repository.readonly_session(branch="main")
    dataset = xr.open_zarr(session.store, consolidated=False)
    available = set(dataset["init_time"].to_numpy().astype("datetime64[us]").tolist())
    missing = [run for run in runs if run not in available]
    print(f"{len(missing)} of {len(runs)} production runs are absent from the store: skipped.")
    tally = TransferTally(
        transferred=read_ledger(),
        stored=sum(item.stat().st_size for item in T925_DIR.rglob("*") if item.is_file()),
        downloaded=len(list(T925_DIR.glob("*.zarr"))),
    )

    def store_of(run: datetime) -> Path:
        return T925_DIR / f"{run:%Y%m%dT%H}.zarr"

    def one(run: datetime) -> None:
        path = store_of(run)
        if path.exists():  # written by another fetch since the plan was made
            return
        tally.reserve(requested=requested_bytes(session=session, dataset=dataset, run=run))
        subset = run_subset(dataset=dataset, run=run).load()
        validate_run(subset=subset, run=run)
        tally.add_run(run=run, stored=write_run(subset=subset, path=path))

    todo = [run for run in runs if run in available and not store_of(run).exists()]
    print(f"{len(todo)} runs to download, {workers} at a time.", flush=True)
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = [pool.submit(one, run) for run in todo]
        for future in as_completed(futures):
            future.result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        write_product_notes(missing=missing, transferred=tally.transferred)


def main() -> None:
    """Run one sub-command."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["commit-times", "measure", "fetch"])
    parser.add_argument("--run", type=datetime.fromisoformat, default="2026-01-15")
    parser.add_argument(
        "--workers", type=int, default=1, help=f"fetch: runs downloaded at once, 1 to {MAX_WORKERS}"
    )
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
        fetch(runs=production_runs(), workers=args.workers)


if __name__ == "__main__":
    main()
