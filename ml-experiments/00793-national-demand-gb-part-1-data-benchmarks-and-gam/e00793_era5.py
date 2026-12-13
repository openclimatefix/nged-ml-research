r"""Experiment 793: download ERA5 over Great Britain and build its population-weighted series.

The GAM trains on the hourly ERA5 2 m temperature and short-wave radiation of Great Britain,
weighted by population over the 14 GSP groups and over Great Britain as a whole
(`tables/population_era5.parquet`, from `e00793_population.py`). This module fetches the two
fields from the Climate Data Store (CDS), cropped on the server to `AREA_NORTH_WEST_SOUTH_EAST`,
and averages them with those weights.

The request plan and the parsing follow experiment 789's ERA5 downloader
(`ml-experiments/00789-france-era5-cams-for-pretraining/e00789_fetch_era5.py` and
`e00789_build_weighted.py`, on the branch `ml-exp-789-france-era5-cams-download`, not on `main` when
this module was written). The functions below are copied from those two files and adapted to
Great Britain's box, two variables, and this experiment's weights. The shared parsing and job
handling are imported from `studies/weather_downloads/era5_solar_variables.py` unchanged.

**The requests.** One request holds one half-year of one variable, because 2 m temperature is an
instantaneous field and short-wave radiation an accumulated field, and the CDS keeps the two under
different step types. A half-year of one variable costs about 26,000 fields, under the store's
limit of 121,000 (6 fields per variable-hour, measured by experiment 789's source module). The
plan runs from 1 January 2016 (three months before `gam_training_start`, so the temperature
smoothers warm up) to 30 November 2026: 22 half-years, 44 requests. `--max-requests` sets how
many requests are in flight at once: 1 by default, because experiment 789's ERA5 fetch shares the
CDS account, and at most 2. `--first-chunks N` fetches only the first N requests, for the
validation of the first chunks. ERA5's hourly accumulations cover the hour that ends at the stamp.

**Stopping.** SIGTERM or Ctrl-C sets a shared stop event. Each worker's wait for its CDS job
checks the event between polls and raises once it is set, so `retrieve_with_cleanup` deletes the
job on the server; the requests not yet started are cancelled. A request still queued at the CDS
after 12 hours is deleted and logged as a failure, and a re-run resumes from the checkpoints.

**Checkpointing and stops.** Each request's archive is parsed into one Parquet file per variable
under `ERA5_DIR/chunks/<variable>/`, written to a `.partial` name and renamed, and the archive is
deleted. A request whose Parquet file exists is skipped. `fetch` refuses to start until a fresh
reviewer's verdict file `review/era5_download_review.md` ends in `PASS`, and stops before the next
request once more than 30 GB is stored under `ERA5_DIR`.

**Output.** `build` writes `GB_PATHS.era5`: one row per series (`GB` and the 14 group letters) and
hour, with `t2m_k`, `ssrd_w_m2` (the hour's accumulation divided by 3,600 s), and `expver` (the
ERA5 release of the hour's temperature: `0001` final, `0005` preliminary ERA5T), plus a README and
a lineage note.

The script needs `cdsapi`, `ecmwf-datastores-client`, and `netCDF4` in the repository's virtual
environment (`uv pip install --python .venv/bin/python cdsapi ecmwf-datastores-client netCDF4`).
It runs on `.venv/bin/python` directly, inside the memory-capped scope that `HANDOVER.md` gives:

```bash
PYTHONPATH=studies/weather_downloads:ml-experiments/<this folder>:<experiment 778's folder> \
  .venv/bin/python ml-experiments/<this folder>/e00793_era5.py {plan,fetch,build} \
  [--max-requests 1|2] [--first-chunks N]
```
"""

import argparse
import concurrent.futures
import importlib
import json
import logging
import signal
import threading
import time
import zipfile
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final, NamedTuple, TypedDict

import numpy as np
import polars as pl
import xarray as xr
from delta_store.nwp import NWP_SIGNIFICAND_BITS
from delta_store.precision import round_to_significand_bits
from e00793_settings import BULK_DATA_DIR, EXPERIMENT_DIR, EXPERIMENT_SLUG, GB_PATHS
from era5_solar_variables import dataset_to_frames, retrieve_with_cleanup
from lineage import write_lineage_note, write_readme

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
_LOG: Final[logging.Logger] = logging.getLogger("e00793_era5")

SCRIPT_PATH: Final[str] = f"ml-experiments/{EXPERIMENT_SLUG}/e00793_era5.py"
SINGLE_LEVELS: Final[str] = "reanalysis-era5-single-levels"
ERA5_DIR: Final[Path] = BULK_DATA_DIR / EXPERIMENT_SLUG / "era5"
CHUNK_DIR: Final[Path] = ERA5_DIR / "chunks"
RECORD_DIR: Final[Path] = ERA5_DIR / "records"
SCRATCH_DIR: Final[Path] = ERA5_DIR / "_scratch"
"""Staging for archives, on the same disk as the chunks; never `/tmp`, which is tmpfs."""
DOWNLOAD_VERDICT: Final[Path] = EXPERIMENT_DIR / "review" / "era5_download_review.md"
WEIGHTS_PATH: Final[Path] = EXPERIMENT_DIR / "tables" / "population_era5.parquet"
FIRST_DATE: Final[date] = date(2016, 1, 1)
LAST_DATE: Final[date] = date(2026, 11, 30)
AREA_NORTH_WEST_SOUTH_EAST: Final[tuple[float, float, float, float]] = (61.5, -8.75, 49.5, 2.25)
"""The request box in degrees, the same box as the 925 hPa download; every weighted cell lies in
it."""
GRID_DEGREES: Final[float] = 0.25
LATITUDES: Final[int] = 49
LONGITUDES: Final[int] = 45
CELLS_PER_HOUR: Final[int] = LATITUDES * LONGITUDES
FIELD_LIMIT: Final[int] = 121_000
FIELDS_PER_VARIABLE_HOUR: Final[int] = 6
MAX_CONCURRENT_REQUESTS: Final[int] = 2
DEFAULT_REQUESTS_IN_FLIGHT: Final[int] = 1
MAX_WAIT_SECONDS: Final[float] = 12 * 3600
LICENCE: Final[str] = (
    "CC-BY-4.0 (https://spdx.org/licenses/CC-BY-4.0), as the CDS catalogue lists "
    "reanalysis-era5-single-levels; contains modified Copernicus Climate Change Service "
    "information."
)
STORED_STOP_BYTES: Final[float] = 30e9
J_PER_M2_TO_W_PER_M2: Final[float] = 1 / 3600
SSRD_FLOOR_J_M2: Final[float] = -10.0
"""The lowest hourly ssrd accepted, J/m². ERA5's de-accumulated hourly radiation holds tiny
negatives (one 2016 chunk reaches -1.9 J/m², about -0.0005 W/m²); the build clips them to 0."""
WEIGHT_TOLERANCE: Final[float] = 1e-6


class Variable(NamedTuple):
    """One ERA5 variable.

    Attributes:
        short_name: The netCDF name, also the folder under `chunks/`.
        cds_name: The CDS request name.
        output_name: The column in the weighted table.
        scale: The factor from the native unit to the output unit.
        minimum: The lowest value accepted, native unit.
        maximum: The highest physical value, native unit.
        clip_negative: Whether the build sets negative values to 0 before weighting.
    """

    short_name: str
    cds_name: str
    output_name: str
    scale: float
    minimum: float
    maximum: float
    clip_negative: bool = False


VARIABLES: Final[tuple[Variable, ...]] = (
    Variable("t2m", "2m_temperature", "t2m_k", 1.0, 220.0, 320.0),
    Variable(
        "ssrd",
        "surface_solar_radiation_downwards",
        "ssrd_w_m2",
        J_PER_M2_TO_W_PER_M2,
        SSRD_FLOOR_J_M2,
        4.0e6,
        clip_negative=True,
    ),
)
BY_NAME: Final[dict[str, Variable]] = {variable.short_name: variable for variable in VARIABLES}


class Chunk(NamedTuple):
    """One request: one variable over one calendar half-year (or part of one)."""

    variable: str
    first: date
    last: date

    @property
    def label(self) -> str:
        """A name unique to the request, such as `t2m_2016-01-01_to_2016-06-30`."""
        return f"{self.variable}_{self.first.isoformat()}_to_{self.last.isoformat()}"

    @property
    def n_hours(self) -> int:
        """The hours the request returns."""
        return ((self.last - self.first).days + 1) * 24

    @property
    def path(self) -> Path:
        """Where the request's rows are stored."""
        return (
            CHUNK_DIR
            / self.variable
            / f"{self.first.isoformat()}_to_{self.last.isoformat()}.parquet"
        )


def _month_end(*, day: date) -> date:
    """Return the last day of the month that holds `day`."""
    return (day.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)


def plan_chunks(*, first: date = FIRST_DATE, last: date = LAST_DATE) -> list[Chunk]:
    """List every request, half-year by half-year, each inside one calendar half-year.

    Args:
        first: The first day; must be the first of a month.
        last: The last day, included; must be the last of a month.

    Returns:
        The requests, ordered by half-year, then variable.

    Raises:
        ValueError: If `first` or `last` is not a month boundary.
    """
    if first.day != 1 or last != _month_end(day=last):
        msg = f"the plan must run whole months, not {first} to {last}"
        raise ValueError(msg)
    chunks = []
    for year in range(first.year, last.year + 1):
        for first_month in (1, 7):
            start = max(date(year, first_month, 1), first)
            end = min(_month_end(day=date(year, first_month + 5, 1)), last)
            if start > end:
                continue
            chunks.extend(Chunk(variable.short_name, start, end) for variable in VARIABLES)
    return chunks


def request_body(*, chunk: Chunk) -> dict[str, object]:
    """Return the CDS request body for one request, naming only the request's months and days."""
    days = [chunk.first + timedelta(days=k) for k in range((chunk.last - chunk.first).days + 1)]
    return {
        "product_type": ["reanalysis"],
        "variable": [BY_NAME[chunk.variable].cds_name],
        "year": sorted({f"{day.year}" for day in days}),
        "month": sorted({f"{day.month:02d}" for day in days}),
        "day": sorted({f"{day.day:02d}" for day in days}),
        "time": [f"{hour:02d}:00" for hour in range(24)],
        "area": list(AREA_NORTH_WEST_SOUTH_EAST),
        "data_format": "netcdf",
        "download_format": "zip",
    }


def expected_cost(*, chunk: Chunk) -> int:
    """Return the store's field count for a request."""
    return chunk.n_hours * FIELDS_PER_VARIABLE_HOUR


def stored_bytes() -> int:
    """Return the bytes stored under `ERA5_DIR`."""
    if not ERA5_DIR.exists():
        return 0
    return sum(path.stat().st_size for path in ERA5_DIR.rglob("*") if path.is_file())


def _credentials() -> tuple[str, str]:
    """Read the Copernicus URL and key from `~/.cdsapirc`; the key is never logged."""
    values: dict[str, str] = {}
    for line in Path.home().joinpath(".cdsapirc").read_text().splitlines():
        name, _, value = line.partition(":")
        values[name.strip()] = value.strip()
    return values["url"], values["key"]


def stoppable_sleep(*, stop: threading.Event) -> Callable[[float], None]:
    """Return a pause function that raises `KeyboardInterrupt` once `stop` is set.

    `retrieve_with_cleanup` deletes its CDS job on any exception raised while it waits, so a stop
    deletes every job in flight.

    Args:
        stop: The shared stop event.

    Returns:
        A function that waits up to its argument in seconds, raising as soon as `stop` is set.
    """

    def pause(seconds: float) -> None:
        if stop.wait(timeout=seconds):
            raise KeyboardInterrupt

    return pause


def write_json_atomic(*, payload: dict[str, object], path: Path) -> None:
    """Write a JSON file to a `.partial` name and rename it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(payload, indent=2, default=str))
    partial.rename(path)


def parse_archive(*, archive: Path, chunk: Chunk) -> pl.DataFrame:
    """Unpack an archive and return the request's variable as a tidy frame.

    Args:
        archive: The downloaded zip (or a bare netCDF file).
        chunk: The request.

    Returns:
        Columns `time` (UTC), `latitude`, `longitude`, `value`, and `expver`.

    Raises:
        ValueError: If the archive holds another variable, or not the requested one.
    """
    scratch = SCRATCH_DIR / chunk.label
    scratch.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as opened:
            members = [
                Path(opened.extract(name, scratch))
                for name in opened.namelist()
                if name.endswith(".nc")
            ]
    else:
        members = [archive]
    frames: dict[str, pl.DataFrame] = {}
    for member in members:
        try:
            with xr.open_dataset(member) as dataset:
                frames |= dataset_to_frames(dataset=dataset, has_expver=True).frames
        finally:
            if member != archive:
                member.unlink(missing_ok=True)
    if set(frames) != {chunk.variable}:
        msg = f"{chunk.label}: the archive holds {sorted(frames)}, not {chunk.variable}"
        raise ValueError(msg)
    return frames[chunk.variable]


def check_chunk(*, frame: pl.DataFrame, chunk: Chunk) -> dict[str, object]:
    """Check one request's rows and return its record.

    Args:
        frame: The output of `parse_archive`.
        chunk: The request.

    Returns:
        The row and hour counts, the minimum and maximum, and the hours per `expver`.

    Raises:
        ValueError: If the rows, hours, cells, span, or duplicates differ from the request, a value
            is NaN, or a value lies outside the variable's physical limits.
    """
    variable = BY_NAME[chunk.variable]
    problems = []
    if frame.height != chunk.n_hours * CELLS_PER_HOUR:
        problems.append(f"{frame.height} rows, expected {chunk.n_hours * CELLS_PER_HOUR}")
    hours = frame["time"].n_unique()
    if hours != chunk.n_hours:
        problems.append(f"{hours} hours, expected {chunk.n_hours}")
    start = datetime.combine(chunk.first, datetime.min.time(), tzinfo=UTC)
    end = datetime.combine(chunk.last, datetime.min.time(), tzinfo=UTC) + timedelta(hours=23)
    if (frame["time"].min(), frame["time"].max()) != (start, end):
        problems.append(f"time spans {frame['time'].min()} to {frame['time'].max()}")
    if frame.select(pl.struct("time", "latitude", "longitude").is_duplicated().any()).item():
        problems.append("duplicate keys")
    north, west, south, east = AREA_NORTH_WEST_SOUTH_EAST
    latitudes = np.sort(frame["latitude"].unique().to_numpy())
    longitudes = np.sort(frame["longitude"].unique().to_numpy())
    if not (
        np.allclose(latitudes, np.linspace(south, north, LATITUDES))
        and np.allclose(longitudes, np.linspace(west, east, LONGITUDES))
    ):
        problems.append("the cells differ from the requested box")
    values = frame["value"].to_numpy()
    if np.isnan(values).any():
        problems.append(f"{int(np.isnan(values).sum())} NaN values")
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    if low < variable.minimum or high > variable.maximum:
        problems.append(f"values span {low} to {high}")
    if problems:
        msg = f"{chunk.label}: " + "; ".join(problems)
        raise ValueError(msg)
    expver = frame.select("time", "expver").unique().group_by("expver").len()
    return {
        "rows": frame.height,
        "hours": hours,
        "minimum": low,
        "maximum": high,
        "expver_hours": dict(expver.iter_rows()),
    }


def cds_client() -> Any:  # cdsapi is installed into the venv only for the ERA5 fetch
    """Return an `ecmwf.datastores.Client` from `~/.cdsapirc`; the key is never logged."""
    url, key = _credentials()
    return importlib.import_module("ecmwf.datastores").Client(url=url, key=key, progress=False)


def run_chunk(
    *, chunk: Chunk, stop: threading.Event, client_factory: Callable[[], Any] = cds_client
) -> dict[str, object]:
    """Fetch, parse, check, and store one request, unless its Parquet file exists or a stop is set.

    Args:
        chunk: The request.
        stop: The shared stop event; once set, the request is not started, or its job is deleted.
        client_factory: Returns the CDS client.

    Returns:
        The request's record.

    Raises:
        RuntimeError: If the stored bytes are above `STORED_STOP_BYTES` before the request.
        KeyboardInterrupt: If the stop is set while the job waits.
    """
    if chunk.path.exists():
        return {"label": chunk.label, "skipped": True}
    if stop.is_set():
        return {"label": chunk.label, "stopped": True}
    if stored_bytes() > STORED_STOP_BYTES:
        msg = f"more than {STORED_STOP_BYTES / 1e9:.0f} GB stored under {ERA5_DIR}; stop and ask"
        raise RuntimeError(msg)
    started = time.monotonic()
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    archive = SCRATCH_DIR / f"{chunk.label}.zip"
    archive.unlink(missing_ok=True)
    retrieve_with_cleanup(
        client=client_factory(),
        collection=SINGLE_LEVELS,
        request=request_body(chunk=chunk),
        destination=archive,
        log=lambda message: _LOG.info("%s: %s", chunk.label, message),
        max_wait_seconds=MAX_WAIT_SECONDS,
        sleep=stoppable_sleep(stop=stop),
    )
    size = archive.stat().st_size
    frame = parse_archive(archive=archive, chunk=chunk).sort(
        "time", "latitude", "longitude", descending=[False, True, False]
    )
    record = check_chunk(frame=frame, chunk=chunk)
    frame = frame.with_columns(
        value=round_to_significand_bits(
            pl.col("value").cast(pl.Float32), keep_bits=NWP_SIGNIFICAND_BITS
        )
    )
    chunk.path.parent.mkdir(parents=True, exist_ok=True)
    partial = chunk.path.with_suffix(".parquet.partial")
    frame.write_parquet(partial, compression="zstd")
    partial.rename(chunk.path)
    archive.unlink(missing_ok=True)
    record |= {
        "label": chunk.label,
        "skipped": False,
        "archive_bytes": size,
        "seconds": round(time.monotonic() - started),
    }
    write_json_atomic(payload=record, path=RECORD_DIR / f"{chunk.label}.json")
    _LOG.info("%s done, archive %.1f MB", chunk.label, size / 1e6)
    return record


def fetch(
    *,
    chunks: list[Chunk],
    in_flight: int = DEFAULT_REQUESTS_IN_FLIGHT,
    client_factory: Callable[[], Any] = cds_client,
) -> None:
    """Run the requests, `in_flight` at a time, after the review gate; stop cleanly on a signal.

    Args:
        chunks: The requests.
        in_flight: Requests in flight at once, 1 or 2.
        client_factory: Returns the CDS client.

    Raises:
        SystemExit: If the review's verdict is missing or does not pass, `in_flight` is out of
            range, a request failed, or the fetch was stopped.
    """
    if not DOWNLOAD_VERDICT.exists() or not DOWNLOAD_VERDICT.read_text().rstrip().endswith("PASS"):
        msg = f"the download review's verdict {DOWNLOAD_VERDICT} is missing or does not pass"
        raise SystemExit(msg)
    if not 1 <= in_flight <= MAX_CONCURRENT_REQUESTS:
        msg = f"--max-requests must be 1 to {MAX_CONCURRENT_REQUESTS}, not {in_flight}"
        raise SystemExit(msg)
    stop = threading.Event()

    def on_sigterm(signum: int, frame: object) -> None:
        """Set the stop and interrupt the main thread, as Ctrl-C would."""
        stop.set()
        raise KeyboardInterrupt

    on_main_thread = threading.current_thread() is threading.main_thread()
    previous_handler = signal.getsignal(signal.SIGTERM)
    if on_main_thread:
        signal.signal(signal.SIGTERM, on_sigterm)
    failures = []
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=in_flight)
    futures = {
        pool.submit(run_chunk, chunk=chunk, stop=stop, client_factory=client_factory): chunk
        for chunk in chunks
    }
    try:
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception:  # noqa: BLE001  # one failed request must not stop the others
                _LOG.exception("=== FAILED %s", futures[future].label)
                failures.append(futures[future].label)
    except KeyboardInterrupt:
        stop.set()
        _LOG.warning("stopping: deleting the jobs in flight and cancelling the rest")
        pool.shutdown(wait=True, cancel_futures=True)
        msg = "stopped by a signal; re-run to resume from the checkpoints"
        raise SystemExit(msg) from None
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        if on_main_thread:
            signal.signal(signal.SIGTERM, previous_handler)
    if failures:
        msg = f"FAILED: {failures}"
        raise SystemExit(msg)


def load_weights(*, path: Path = WEIGHTS_PATH) -> pl.DataFrame:
    """Read the ERA5 population weights, one row per series and grid point.

    Args:
        path: The output of `e00793_population.py`.

    Returns:
        Columns `series_id`, `latitude`, `longitude` (rounded to 0.01 degree), and `weight`.

    Raises:
        ValueError: If a series' weights do not sum to 1, or a point lies off the 0.25 degree grid.
    """
    weights = pl.read_parquet(path).select(
        series_id="group",
        latitude=pl.col("latitude").round(2),
        longitude=pl.col("longitude").round(2),
        weight="weight",
    )
    sums = weights.group_by("series_id").agg(pl.col("weight").sum())
    if sums.filter((pl.col("weight") - 1.0).abs() > WEIGHT_TOLERANCE).height:
        msg = "a series' ERA5 weights do not sum to 1"
        raise ValueError(msg)
    off_grid = weights.filter(
        ((pl.col("latitude") / GRID_DEGREES).round(6) % 1 != 0)
        | ((pl.col("longitude") / GRID_DEGREES).round(6) % 1 != 0)
    )
    if off_grid.height:
        msg = f"{off_grid.height} weighted points lie off the 0.25 degree grid"
        raise ValueError(msg)
    return weights


def weighted_chunk(*, frame: pl.DataFrame, weights: pl.DataFrame, variable: str) -> pl.DataFrame:
    """Return the population-weighted mean of one chunk, per series and hour.

    A variable whose `clip_negative` is true has every negative grid-cell value set to 0 before
    the weighting.

    Args:
        frame: One chunk's rows (`time`, `latitude`, `longitude`, `value`, `expver`).
        weights: The output of `load_weights`.
        variable: The chunk's variable.

    Returns:
        Columns `series_id`, `time` (naive UTC), the variable's output column, and `expver`.

    Raises:
        ValueError: If a weighted point is missing from the chunk.
    """
    spec = BY_NAME[variable]
    if spec.clip_negative:
        frame = frame.with_columns(value=pl.col("value").clip(lower_bound=0.0))
    joined = frame.with_columns(
        latitude=pl.col("latitude").round(2), longitude=pl.col("longitude").round(2)
    ).join(weights, on=["latitude", "longitude"], how="inner")
    found = joined.select("latitude", "longitude").n_unique()
    needed = weights.select("latitude", "longitude").n_unique()
    if found != needed:
        msg = f"{variable}: {found} of the {needed} weighted points found in the chunk"
        raise ValueError(msg)
    out = joined.group_by("series_id", "time").agg(
        value=(pl.col("value").cast(pl.Float64) * pl.col("weight")).sum(),
        weight_sum=pl.col("weight").sum(),
        expver=pl.col("expver").first(),
    )
    if out.filter((pl.col("weight_sum") - 1.0).abs() > WEIGHT_TOLERANCE).height:
        msg = f"{variable}: a series-hour's weights do not sum to 1"
        raise ValueError(msg)
    return out.select(
        "series_id",
        time=pl.col("time").dt.convert_time_zone("UTC").dt.replace_time_zone(None),
        **{spec.output_name: pl.col("value") * spec.scale},
        expver="expver",
    )


class NegativeCells(TypedDict):
    """The negative cell-hours of one variable across the chunks."""

    negative_cell_hours: int
    minimum: float | None


def negative_cells(*, chunks: list[Chunk], variable: str) -> NegativeCells:
    """Count the variable's negative cell-hours across the chunks, before any clip.

    The values are the stored chunk values, already cast to Float32 and rounded to
    `NWP_SIGNIFICAND_BITS`, so the minimum differs from the raw value by a few parts in a thousand;
    the rounding keeps the sign, so the count is exact.

    Args:
        chunks: The requests (every file must exist).
        variable: The variable's short name.

    Returns:
        `negative_cell_hours` and `minimum` (native unit, after the Float32 rounding; None when no
        chunk holds the variable).
    """
    count: int = 0
    low: float | None = None
    for chunk in chunks:
        if chunk.variable != variable:
            continue
        values = pl.read_parquet(chunk.path, columns=["value"])["value"].to_numpy()
        count += int((values < 0).sum())
        chunk_low = float(values.min())
        low = chunk_low if low is None else min(low, chunk_low)
    return NegativeCells(negative_cell_hours=count, minimum=low)


def build(*, chunks: list[Chunk]) -> pl.DataFrame:
    """Write the population-weighted table, its README, and its lineage note.

    Args:
        chunks: The requests whose files the table reads (every one must exist).

    Returns:
        The table.

    Raises:
        FileNotFoundError: If a request's file is missing.
    """
    missing = [chunk.label for chunk in chunks if not chunk.path.exists()]
    if missing:
        msg = f"{len(missing)} requests not fetched, e.g. {missing[:3]}"
        raise FileNotFoundError(msg)
    weights = load_weights()
    clipped = negative_cells(chunks=chunks, variable="ssrd")
    _LOG.info(
        "ssrd: %d cell-hours below 0 set to 0 (minimum %s J/m², as stored after Float32 rounding)",
        clipped["negative_cell_hours"],
        clipped["minimum"],
    )
    per_variable = {
        variable.short_name: pl.concat(
            weighted_chunk(
                frame=pl.read_parquet(chunk.path), weights=weights, variable=chunk.variable
            )
            for chunk in chunks
            if chunk.variable == variable.short_name
        )
        for variable in VARIABLES
    }
    table = (
        per_variable["t2m"]
        .join(
            per_variable["ssrd"].drop("expver"), on=["series_id", "time"], how="full", coalesce=True
        )
        .sort("series_id", "time")
    )
    path = GB_PATHS.era5
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".parquet.partial")
    table.write_parquet(partial, compression="zstd")
    partial.rename(path)
    write_lineage_note(
        product_dir=path.parent,
        source_address=f"Copernicus Climate Data Store, {SINGLE_LEVELS}",
        request_description=(
            f"ERA5 hourly 2 m temperature and surface solar radiation downwards, "
            f"{chunks[0].first} to {chunks[-1].last}, Great Britain box, averaged with "
            "experiment 793's population weights"
        ),
        variables=[variable.short_name for variable in VARIABLES],
        extra={
            "script": SCRIPT_PATH,
            "rows": table.height,
            "series": sorted(table["series_id"].unique().to_list()),
            "requests": len(chunks),
            "licence": LICENCE,
            "source_adapted_from": "e00789_fetch_era5.py and e00789_build_weighted.py",
            "ssrd_negative_cell_hours_set_to_zero": clipped["negative_cell_hours"],
            "ssrd_minimum_before_clip_j_m2": clipped["minimum"],
        },
    )
    nulls = table.null_count().row(0, named=True)
    write_readme(
        product_dir=path.parent,
        product_name="ERA5 hourly, population-weighted over Great Britain and its 14 GSP groups",
        source_web_page=(
            "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels"
        ),
        script_path=SCRIPT_PATH,
        columns={
            "series_id": f"`GB` or a GSP group letter. Type `{table.schema['series_id']}`.",
            "time": (f"Naive UTC stamp. Type `{table.schema['time']}`, {nulls['time']} nulls."),
            "t2m_k": (
                "2 m temperature at the stamp, kelvin, population-weighted. "
                f"{nulls['t2m_k']} nulls."
            ),
            "ssrd_w_m2": (
                "Downward short-wave radiation at the surface over the hour ending at the stamp, "
                f"W/m², population-weighted. {nulls['ssrd_w_m2']} nulls."
            ),
            "expver": "ERA5 release of the hour's temperature: `0001` final, `0005` ERA5T.",
        },
        missing_value_convention=(
            "Polars null where one variable lacks an hour the other has; the counts above are "
            "read off the written file."
        ),
        gotchas=[
            "`ssrd_w_m2` covers the hour ending at the stamp; `t2m_k` is the value at the stamp.",
            (
                "ERA5's de-accumulated hourly ssrd holds tiny negatives (down to -1.9 J/m² in "
                "2016); the build sets every negative grid-cell value to 0 before weighting, and "
                "`lineage.json` records the count and the minimum."
            ),
            (
                "The newest weeks are ERA5T (`expver` 0005), which ECMWF may revise when the "
                "final release replaces them."
            ),
        ],
        external_docs={
            "ERA5 documentation": (
                "https://confluence.ecmwf.int/display/CKB/ERA5%3A+data+documentation"
            ),
        },
        lineage_filenames=["lineage.json"],
    )
    _LOG.info("wrote %s: %d rows", path, table.height)
    return table


def main() -> None:
    """Print the plan, run the fetch, or build the weighted table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["plan", "fetch", "build"])
    parser.add_argument(
        "--max-requests",
        type=int,
        default=DEFAULT_REQUESTS_IN_FLIGHT,
        help="CDS requests in flight at once (1 or 2); 1 while experiment 789's fetch runs.",
    )
    parser.add_argument(
        "--first-chunks", type=int, default=None, help="Fetch only the first N requests."
    )
    args = parser.parse_args()
    chunks = plan_chunks()
    too_big = [chunk.label for chunk in chunks if expected_cost(chunk=chunk) > FIELD_LIMIT]
    if too_big:
        msg = f"requests above the field limit: {too_big}"
        raise SystemExit(msg)
    if args.command == "plan":
        for chunk in chunks:
            print(chunk.label, expected_cost(chunk=chunk))
        print(f"{len(chunks)} requests; first body {json.dumps(request_body(chunk=chunks[0]))}")
    elif args.command == "fetch":
        fetch(
            chunks=chunks[: args.first_chunks] if args.first_chunks else chunks,
            in_flight=args.max_requests,
        )
    else:
        build(chunks=chunks)


if __name__ == "__main__":
    main()
