"""Experiment 778: download ECMWF ENS over mainland France from Dynamical, one file per run.

Run, on the workstation:

```bash
export DATA_PATH_INTERNAL=<shared data folder> PYTHONUNBUFFERED=1
export PYTHONPATH=src:studies/weather_downloads
systemd-run --user --scope --quiet -p MemoryMax=8G -p MemorySwapMax=0 -p AllowedCPUs=8-15 \
    .venv/bin/python \
    ml-experiments/00778-national-demand-france-part-1-data-benchmarks-and-gam/e00778_fetch_ens.py \
    --workers 4
```

Add `--measure-one --out-dir <scratch folder>` to fetch only the newest complete run into a scratch
folder and print its size, its time, its value ranges, and an extrapolation to every run.

**What is fetched.** Dynamical's `ecmwf-ifs-ens-forecast-15-day-0-25-degree` Icechunk repository
(anonymous S3, `us-west-2`), which holds the 00:00 UTC runs only: every run from 15 October 2020
(or `--start`) to the newest in the store (or `--end`), all 51 members, leads 0 to 72 hours (25
three-hourly leads), the box 41.0 to 51.5 °N and 5.5 °W to 10.0 °E (43 by 63 cells, Corsica
included), and the 8 variables in `VARIABLES`.

**Each run is one Zarr v3 store**, `<init>.zarr`, holding one array per variable shaped (lead_time,
ensemble_member, latitude, longitude) as one chunk, compressed with Blosc zstd and bit-shuffle.
Zarr is chosen over NetCDF4 because the source is Zarr, xarray writes Zarr v3 with no extra
library (neither `netCDF4` nor `h5netcdf` is installed here), and a whole-run chunk reads back in
one request. Each store is written to `<init>.zarr.partial` and renamed when complete, so a crash
never leaves a store that looks finished. A rerun skips every run whose store exists.

**Values are cast to float32 and rounded to `NWP_SIGNIFICAND_BITS` significand bits** with
`delta_store.precision.round_to_significand_bits`, so zstd finds repetition. Coordinates and times
are never rounded. The radiation and precipitation fields are means over the preceding 3-hour step,
not accumulations since the start of the run, so no de-accumulation precedes the rounding.

**Runs are fetched newest first**, so a run stopped by the disk floor or by hand has the most
recent runs, which the scored folds need, rather than the oldest.

**Concurrency.** Dynamical stores each variable as chunks of 1 run, 85 leads, 51 members, and 32 by
32 cells (8°), so the box touches 9 chunks per variable and run; every chunk must be read whole,
which is why the transfer is far larger than the file kept. `--workers` runs are fetched at once;
within a run the variables are read one after another, and Zarr reads each variable's 9 chunks
concurrently. Two one-run measurements took 39 to 49 s and 244 to 448 MB of transfer with one worker
(the larger figure counted a concurrent download too), and the process peaked at 0.75 GB,
so about 8 workers fill the 600 Mbps link inside the 8 GB memory limit; the default is 4.

**Failures.** A run whose every value is NaN is missing on Dynamical's side: it is recorded in
`missing_inits.json` and skipped, not counted as a failure, and a rerun checks it again. A run
within `INCOMPLETE_GRACE_DAYS` of the store's newest run that has NaN where values are expected may
still be arriving, and is skipped the same way. An older run with unexpected NaN is written, and its
NaN count is kept in the store's attributes and the lineage note. Any other error is retried
`RETRIES` times with a doubling pause, each retry logged; a run that still fails is logged, the
other runs carry on, and the script exits non-zero at the end.

**Disk floor.** The script refuses to start, and stops cleanly after the run in hand, when the free
space on the output filesystem is below `MIN_FREE_BYTES`.
"""

import argparse
import fcntl
import json
import shutil
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final, Literal, TypedDict

import icechunk
import numpy as np
import polars as pl
import xarray as xr
import zarr
from delta_store.nwp import NWP_SIGNIFICAND_BITS
from delta_store.precision import round_to_significand_bits
from lineage import write_lineage_note, write_readme
from studies.experiment_store import ML_EXPERIMENTS_DATA_DIR
from zarr.codecs import BloscCodec

InitStatusType = Literal["written", "missing", "incomplete"]


class InitOutcome(TypedDict):
    """What happened to one run."""

    init: str
    status: InitStatusType
    unexpected_nan: int
    seconds: float


class EnsSummary(TypedDict):
    """Facts about the written stores, read back from their metadata."""

    inits_requested: int
    inits_written: int
    first_init: str | None
    last_init: str | None
    dtype_and_shape: dict[str, list[str]]
    nan_counts: dict[str, int]
    min: dict[str, float]
    max: dict[str, float]
    inits_with_unexpected_nan: dict[str, int]
    bytes_on_disk: int


class VariableStats(TypedDict):
    """Per-variable facts computed from the rounded values written to one store."""

    nan: int
    min: float
    mean: float
    max: float


EXPERIMENT_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00778-national-demand-france-part-1-data-benchmarks-and-gam"
)
ENS_DIR: Final[Path] = EXPERIMENT_DIR / "inputs" / "ens"
SCRIPT_PATH: Final[str] = (
    "ml-experiments/00778-national-demand-france-part-1-data-benchmarks-and-gam/e00778_fetch_ens.py"
)

STORE_BUCKET: Final[str] = "dynamical-ecmwf-ifs-ens"
STORE_PREFIX: Final[str] = "ecmwf-ifs-ens-forecast-15-day-0-25-degree/v0.1.0.icechunk"
STORE_REGION: Final[str] = "us-west-2"
STORE_ADDRESS: Final[str] = f"s3://{STORE_BUCKET}/{STORE_PREFIX}"
CATALOGUE_PAGE: Final[str] = (
    "https://dynamical.org/catalog/ecmwf-ifs-ens-forecast-15-day-0-25-degree/"
)

VARIABLES: Final[tuple[str, ...]] = (
    "temperature_2m",
    "dew_point_temperature_2m",
    "downward_short_wave_radiation_flux_surface",
    "downward_long_wave_radiation_flux_surface",
    "wind_u_10m",
    "wind_v_10m",
    "precipitation_surface",
    "temperature_925hpa",
)
STEP_AVERAGED_VARIABLES: Final[frozenset[str]] = frozenset(
    {
        "downward_short_wave_radiation_flux_surface",
        "downward_long_wave_radiation_flux_surface",
        "precipitation_surface",
    }
)
"""Variables whose value is the mean since the previous step, so lead 0 has no value (NaN)."""

LATITUDE_NORTH: Final[float] = 51.5
LATITUDE_SOUTH: Final[float] = 41.0
LONGITUDE_WEST: Final[float] = -5.5
LONGITUDE_EAST: Final[float] = 10.0
EXPECTED_CELLS: Final[tuple[int, int]] = (43, 63)
MAX_LEAD: Final[np.timedelta64] = np.timedelta64(72, "h")
EXPECTED_LEADS: Final[int] = 25
EXPECTED_MEMBERS: Final[int] = 51
FIRST_INIT: Final[date] = date(2020, 10, 15)

MIN_FREE_BYTES: Final[int] = 200 * 10**9
"""The free-space floor of the output filesystem, 200 GB."""
RETRIES: Final[int] = 5
RETRY_FIRST_PAUSE_S: Final[float] = 15.0
INCOMPLETE_GRACE_DAYS: Final[int] = 2
LINK_RATE_BYTES_PER_S: Final[float] = 600e6 / 8
"""The 600 Mbps the download may use, for the time extrapolation's lower bound."""
COMPRESSOR: Final[BloscCodec] = BloscCodec(cname="zstd", clevel=5, shuffle="bitshuffle")

APPROVAL: Final[str] = (
    "the maintainer approved this download on the workstation on 11 December 2026: "
    '"100 GB (or even 200 GB) is fine to download on the workstation", and later approved a '
    "transfer of up to about 0.9 TB that keeps 40 to 80 GB on disk."
)
RUN_LINE: Final[str] = (
    "systemd-run --user --scope --quiet -p MemoryMax=8G -p MemorySwapMax=0 -p AllowedCPUs=8-15 "
    f".venv/bin/python {SCRIPT_PATH} --workers 8 --out-dir "
    "<research checkout>/data/ml-experiments/"
    "00778-national-demand-france-part-1-data-benchmarks-and-gam/inputs/ens"
)

VARIABLE_NOTES: Final[dict[str, str]] = {
    "temperature_2m": "2 m air temperature (ECMWF `2t`), °C, instantaneous at `valid_time`.",
    "dew_point_temperature_2m": "2 m dew point (ECMWF `2d`), °C, instantaneous.",
    "downward_short_wave_radiation_flux_surface": "Surface downward short-wave radiation flux "
    "(`sdswrf`), W/m², mean over the 3 hours ending at `valid_time`; NaN at lead 0.",
    "downward_long_wave_radiation_flux_surface": "Surface downward long-wave radiation flux "
    "(`sdlwrf`), W/m², mean over the 3 hours ending at `valid_time`; NaN at lead 0.",
    "wind_u_10m": "10 m eastward wind component (`10u`), m/s, instantaneous.",
    "wind_v_10m": "10 m northward wind component (`10v`), m/s, instantaneous.",
    "precipitation_surface": "Precipitation rate (`prate`), kg m⁻² s⁻¹ (mm/s), mean over the 3 "
    "hours ending at `valid_time`; NaN at lead 0. Multiply by 3,600 for mm/h.",
    "temperature_925hpa": "Air temperature at 925 hPa (`t`), °C, instantaneous.",
}


def open_store() -> xr.Dataset:
    """Open the newest snapshot of Dynamical's ENS repository, lazily, with no Dask.

    Returns:
        The whole dataset; nothing is read until a variable is indexed.
    """
    storage = icechunk.s3_storage(
        bucket=STORE_BUCKET, prefix=STORE_PREFIX, region=STORE_REGION, anonymous=True
    )
    session = icechunk.Repository.open(storage).readonly_session("main")
    return xr.open_zarr(session.store, chunks=None)


def _box(*, data_array: xr.DataArray) -> xr.DataArray:
    """Select leads 0 to 72 hours and the France box from a variable or coordinate."""
    return data_array.sel(
        lead_time=slice(None, MAX_LEAD),
        latitude=slice(LATITUDE_NORTH, LATITUDE_SOUTH),
        longitude=slice(LONGITUDE_WEST, LONGITUDE_EAST),
    )


def check_store(*, dataset: xr.Dataset) -> None:
    """Fail fast unless every variable exists and the box has the expected leads and cells.

    Args:
        dataset: The ENS store, as opened by `open_store`.

    Raises:
        ValueError: If a variable is missing, or the leads, members, or cells differ from the
            expected 25 leads 3 hours apart, 51 members, and 43 by 63 cells.
    """
    missing = [name for name in VARIABLES if name not in dataset.data_vars]
    if missing:
        msg = f"variables not in the store: {missing}"
        raise ValueError(msg)
    template = _box(data_array=dataset[VARIABLES[0]])
    leads = template["lead_time"].to_numpy()
    expected_leads = np.arange(EXPECTED_LEADS) * np.timedelta64(3, "h")
    if not np.array_equal(leads.astype("timedelta64[h]"), expected_leads):
        msg = f"unexpected leads: {leads.astype('timedelta64[h]')}"
        raise ValueError(msg)
    cells = (template.sizes["latitude"], template.sizes["longitude"])
    if cells != EXPECTED_CELLS or template.sizes["ensemble_member"] != EXPECTED_MEMBERS:
        msg = f"unexpected box: cells {cells}, members {template.sizes['ensemble_member']}"
        raise ValueError(msg)


def init_times(*, dataset: xr.Dataset, start: date, end: date | None) -> list[np.datetime64]:
    """Return the store's runs from `start` to `end` (both included), newest first."""
    inits = dataset["init_time"].to_numpy().astype("datetime64[ns]")
    keep = inits >= np.datetime64(start.isoformat(), "ns")
    if end is not None:
        keep &= inits <= np.datetime64(end.isoformat(), "ns")
    return list(np.sort(inits[keep])[::-1])


def _init_label(*, init: np.datetime64) -> str:
    """Return `YYYY-MM-DDTHH`, the run's name in file names and logs."""
    return str(init.astype("datetime64[h]"))


def round_values(*, values: np.ndarray) -> np.ndarray:
    """Cast to float32 and round to `NWP_SIGNIFICAND_BITS` significand bits, keeping NaN.

    Args:
        values: The array to round.

    Returns:
        A float32 array of `values`' shape.
    """
    flat = pl.Series("value", values.astype(np.float32).ravel(), dtype=pl.Float32)
    rounded = pl.DataFrame([flat]).select(
        round_to_significand_bits(pl.col("value"), keep_bits=NWP_SIGNIFICAND_BITS)
    )
    return rounded.to_series().to_numpy().reshape(values.shape)


def fetch_init(*, dataset: xr.Dataset, init: np.datetime64) -> xr.Dataset:
    """Read the box of every variable for one run, rounded, with its coordinates unrounded.

    Args:
        dataset: The ENS store, as opened by `open_store`.
        init: The run's initialisation time.

    Returns:
        A dataset of the 8 variables, dims (lead_time, ensemble_member, latitude, longitude),
        float32, with `init_time` as a scalar coordinate and `valid_time` per lead.
    """
    arrays: dict[str, xr.DataArray] = {}
    for name in VARIABLES:
        boxed = _box(data_array=dataset[name].sel(init_time=init))
        values = round_values(values=boxed.to_numpy())
        arrays[name] = xr.DataArray(
            values, dims=boxed.dims, coords=boxed.coords, attrs=dict(boxed.attrs)
        )
    fetched = xr.Dataset(arrays)
    fetched = fetched.drop_vars(
        [c for c in fetched.coords if c not in fetched.dims and c != "init_time"]
    )
    return fetched.assign_coords(valid_time=fetched["init_time"] + fetched["lead_time"])


def variable_stats(*, fetched: xr.Dataset) -> dict[str, VariableStats]:
    """Return NaN counts and the min, mean, and max of each variable over its finite values."""
    stats: dict[str, VariableStats] = {}
    for name in VARIABLES:
        values = fetched[name].to_numpy()
        finite = values[np.isfinite(values)]
        stats[name] = {
            "nan": int(np.isnan(values).sum()),
            "min": float(finite.min()) if finite.size else float("nan"),
            "mean": float(finite.mean(dtype=np.float64)) if finite.size else float("nan"),
            "max": float(finite.max()) if finite.size else float("nan"),
        }
    return stats


def expected_nan_count(*, fetched: xr.Dataset) -> int:
    """Return how many NaN a complete run has: lead 0 of every step-averaged variable."""
    lead_zero_size = int(fetched[VARIABLES[0]].isel(lead_time=0).size)
    return lead_zero_size * len(STEP_AVERAGED_VARIABLES)


def write_store(*, fetched: xr.Dataset, path: Path) -> None:
    """Write one run to a Zarr v3 store through a `.partial` directory, then rename it."""
    partial = path.with_name(path.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    encoding = {
        name: {"compressors": (COMPRESSOR,), "chunks": fetched[name].shape} for name in VARIABLES
    }
    fetched.to_zarr(partial, mode="w", zarr_format=3, consolidated=False, encoding=encoding)
    partial.rename(path)


def _fetch_with_retries(*, dataset: xr.Dataset, init: np.datetime64, label: str) -> xr.Dataset:
    """Call `fetch_init`, retrying an error `RETRIES` times with a doubling pause, each logged.

    Args:
        dataset: The ENS store, as opened by `open_store`.
        init: The run's initialisation time.
        label: The run's name, for log lines and the error message.

    Returns:
        The fetched run.

    Raises:
        RuntimeError: When every retry fails; the last error is chained.
    """
    attempt = 0
    while True:
        try:
            return fetch_init(dataset=dataset, init=init)
        except (icechunk.IcechunkError, OSError, TimeoutError, RuntimeError) as error:
            if attempt == RETRIES:
                msg = f"{label}: gave up after {RETRIES} retries"
                raise RuntimeError(msg) from error
            pause = RETRY_FIRST_PAUSE_S * 2**attempt
            print(f"{label}: {type(error).__name__}: {error}; retry in {pause:.0f} s", flush=True)
            time.sleep(pause)
            attempt += 1


def process_init(
    *, dataset: xr.Dataset, init: np.datetime64, out_dir: Path, newest_init: np.datetime64
) -> InitOutcome:
    """Fetch, classify, and write one run.

    Args:
        dataset: The ENS store, as opened by `open_store`.
        init: The run's initialisation time.
        out_dir: The folder to write the run's Zarr store into.
        newest_init: The store's newest initialisation time, against which a recent run's unexpected
            NaNs mark the run incomplete rather than written.

    Returns:
        The run's outcome.
    """
    label = _init_label(init=init)
    started = time.monotonic()
    fetched = _fetch_with_retries(dataset=dataset, init=init, label=label)
    stats = variable_stats(fetched=fetched)
    total_nan = sum(s["nan"] for s in stats.values())
    total_values = sum(int(fetched[name].size) for name in VARIABLES)
    unexpected = total_nan - expected_nan_count(fetched=fetched)
    seconds = time.monotonic() - started
    if total_nan == total_values:
        return {
            "init": label,
            "status": "missing",
            "unexpected_nan": unexpected,
            "seconds": seconds,
        }
    recent = newest_init - init < np.timedelta64(INCOMPLETE_GRACE_DAYS, "D")
    if unexpected > 0 and recent:
        return {
            "init": label,
            "status": "incomplete",
            "unexpected_nan": unexpected,
            "seconds": seconds,
        }
    fetched.attrs = {
        "source": STORE_ADDRESS,
        "init_time": label,
        "rounded_to_significand_bits": NWP_SIGNIFICAND_BITS,
        "unexpected_nan": unexpected,
        "variable_stats": json.dumps(stats),
        "written_at_utc": datetime.now(tz=UTC).isoformat(),
    }
    write_store(fetched=fetched, path=out_dir / f"{label}.zarr")
    return {
        "init": label,
        "status": "written",
        "unexpected_nan": unexpected,
        "seconds": time.monotonic() - started,
    }


def free_bytes(*, path: Path) -> int:
    """Return the free bytes on the filesystem holding `path`."""
    return shutil.disk_usage(path).free


def _received_bytes() -> int:
    """Return the bytes received on every network interface but loopback, from `/proc/net/dev`.

    The count is system-wide, so a concurrent download inflates the difference a little.
    """
    total = 0
    for line in Path("/proc/net/dev").read_text().splitlines()[2:]:
        interface, counters = line.split(":", maxsplit=1)
        if interface.strip() != "lo":
            total += int(counters.split()[0])
    return total


def _directory_bytes(*, path: Path) -> int:
    """Return the summed size of every file under `path`."""
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _write_json(*, payload: object, path: Path) -> None:
    """Write `payload` as JSON through a `.partial` file."""
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(payload, indent=1, default=str))
    partial.rename(path)


# Notes.


def summarise_written(*, out_dir: Path, labels: list[str]) -> EnsSummary:
    """Read every written store's metadata and attributes, and aggregate them.

    Only metadata are read: the shapes and dtypes come from each array's Zarr metadata, and the
    NaN counts and value ranges from the statistics each store carries, which were computed from
    the rounded values that were written.

    Args:
        out_dir: The folder holding the runs' Zarr stores.
        labels: The labels of the runs requested.

    Returns:
        The summary written into the lineage note and quoted by the README.
    """
    present = [label for label in labels if (out_dir / f"{label}.zarr").exists()]
    shapes: dict[str, set[str]] = {name: set() for name in VARIABLES}
    nan_totals = dict.fromkeys(VARIABLES, 0)
    minima = dict.fromkeys(VARIABLES, float("inf"))
    maxima = dict.fromkeys(VARIABLES, float("-inf"))
    with_unexpected_nan: dict[str, int] = {}
    for label in present:
        group = zarr.open_group(out_dir / f"{label}.zarr", mode="r")
        stats: dict[str, VariableStats] = json.loads(str(group.attrs["variable_stats"]))
        unexpected = int(str(group.attrs["unexpected_nan"]))
        if unexpected:
            with_unexpected_nan[label] = unexpected
        for name in VARIABLES:
            array = group[name]
            if not isinstance(array, zarr.Array):
                msg = f"{label}: {name} is not an array"
                raise TypeError(msg)
            shapes[name].add(f"{array.dtype} {array.shape}")
            nan_totals[name] += stats[name]["nan"]
            minima[name] = min(minima[name], stats[name]["min"])
            maxima[name] = max(maxima[name], stats[name]["max"])
    return {
        "inits_requested": len(labels),
        "inits_written": len(present),
        "first_init": min(present) if present else None,
        "last_init": max(present) if present else None,
        "dtype_and_shape": {name: sorted(values) for name, values in shapes.items()},
        "nan_counts": nan_totals,
        "min": minima,
        "max": maxima,
        "inits_with_unexpected_nan": with_unexpected_nan,
        "bytes_on_disk": sum(_directory_bytes(path=out_dir / f"{label}.zarr") for label in present),
    }


def write_notes(*, out_dir: Path, summary: EnsSummary, missing: dict[str, str]) -> None:
    """Write the README and the lineage note from the summary of the written stores."""
    write_lineage_note(
        product_dir=out_dir,
        source_address=STORE_ADDRESS,
        request_description="ecmwf-ifs-ens-forecast-15-day-0-25-degree v0.1.0: 00:00 UTC runs, "
        "51 members, leads 0 to 72 h, latitude 41.0 to 51.5, longitude -5.5 to 10.0, variables "
        + ", ".join(VARIABLES),
        variables=list(VARIABLES),
        extra={"summary": summary, "missing_or_incomplete_inits": missing, "approval": APPROVAL},
        filename="lineage_ens.json",
    )
    columns = {
        "<init>.zarr": "One Zarr v3 store per 00:00 UTC run, named by its init time "
        "(`YYYY-MM-DDTHH`). Arrays as written: "
        + "; ".join(f"`{k}` {', '.join(v)}" for k, v in summary["dtype_and_shape"].items())
        + ".",
        "init_time": "Scalar coordinate: the run's start, UTC.",
        "lead_time": "Hours after `init_time`, 0 to 72 in steps of 3 (timedelta).",
        "valid_time": "`init_time` + `lead_time`, UTC, per lead.",
        "ensemble_member": "0 is the control member, 1 to 50 the perturbed members.",
        "latitude": "Cell centre, degrees north, 51.5 down to 41.0 (descending), 0.25° apart.",
        "longitude": "Cell centre, degrees east, -5.5 to 10.0, 0.25° apart.",
    } | {name: VARIABLE_NOTES[name] for name in VARIABLES}
    write_readme(
        product_dir=out_dir,
        product_name="ECMWF IFS ENS 0.25°, 00:00 UTC runs, mainland France box (Dynamical)",
        source_web_page=CATALOGUE_PAGE,
        script_path=SCRIPT_PATH,
        columns=columns,
        missing_value_convention=(
            "NaN (the Zarr fill value). Every step-averaged variable is NaN at lead 0 by "
            "construction. Per-variable NaN totals over the written runs: "
            + ", ".join(f"`{k}` {v}" for k, v in summary["nan_counts"].items())
            + ". Runs with NaN beyond lead 0 of the averaged variables are listed under "
            "`summary.inits_with_unexpected_nan` in the lineage note, and runs missing on "
            "Dynamical's side under `missing_or_incomplete_inits`."
        ),
        gotchas=[
            f"Approval: {APPROVAL}",
            f"Run line: `{RUN_LINE}`.",
            (
                "Location: the stores live on the root filesystem under the research checkout's "
                "`data/` folder, because the shared data filesystem had too little free space, and "
                "`inputs/ens` in the experiment's folder under `DATA_PATH_INTERNAL` is a symlink "
                "to them. The template sentence above about issue 841 and "
                "`data/studies/downloads/` does not apply to this download."
            ),
            (
                "Time convention per variable, from the catalogue page and each variable's "
                "`step_type` attribute: `temperature_2m`, `dew_point_temperature_2m`, "
                "`wind_u_10m`, `wind_v_10m`, and `temperature_925hpa` are instantaneous values "
                "at `valid_time`; `downward_short_wave_radiation_flux_surface`, "
                "`downward_long_wave_radiation_flux_surface`, and `precipitation_surface` are "
                "averages since the previous forecast step, so each value is the mean over the "
                "3 hours ending at `valid_time`, and lead 0 is NaN. None is accumulated since "
                "the start of the run."
            ),
            (
                "`precipitation_surface` is a rate in kg m⁻² s⁻¹, equal to mm/s; the mean "
                "over a 3-hour step in mm is the value times 10,800."
            ),
            "Temperatures and dew point are in °C, not K.",
            (
                "Values are float32 rounded to 13 significand bits (relative error at most "
                "1.2e-4); Dynamical's own values were already rounded before that."
            ),
            (
                "`latitude` runs north to south. The box includes Corsica, and sea cells; "
                "weight by population or a land mask before averaging."
            ),
            (
                "Dynamical builds runs before 2024-04-01 from ECMWF's MARS archive and later "
                "runs from ECMWF Open Data, so check any long series for a step at that date."
            ),
            (
                "The store's `ingested_forecast_length` coordinate is NaT for every run in "
                "v0.1.0, so a missing run is recognised from its values: a run whose every "
                "value is NaN is recorded as missing and skipped."
            ),
            (
                "Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) and ECMWF's "
                "terms of use (https://apps.ecmwf.int/datasets/licences/general/). Attribution: "
                "ECMWF IFS ENS forecast data processed by dynamical.org from ECMWF Open Data."
            ),
        ],
        external_docs={
            "Dynamical catalogue page": CATALOGUE_PAGE,
            "ECMWF IFS documentation": "https://www.ecmwf.int/en/publications/ifs-documentation",
            "ECMWF open data licence": "https://www.ecmwf.int/en/forecasts/datasets/open-data",
        },
        lineage_filenames=["lineage_ens.json"],
        filename="README.md",
    )


# Running.


def _check_disk(*, out_dir: Path) -> int:
    """Return the free bytes, or exit non-zero with the reason when below the floor."""
    free = free_bytes(path=out_dir)
    if free < MIN_FREE_BYTES:
        print(
            f"STOP: {free / 1e9:.0f} GB free on the filesystem of {out_dir}, below the "
            f"{MIN_FREE_BYTES / 1e9:.0f} GB floor",
            flush=True,
        )
        sys.exit(2)
    return free


def run_measure_one(
    *, dataset: xr.Dataset, out_dir: Path, inits: list[np.datetime64], all_inits: int, workers: int
) -> None:
    """Fetch the newest complete run into `out_dir`, print its numbers, and extrapolate."""
    for init in inits[:5]:
        received_before = _received_bytes()
        outcome = process_init(dataset=dataset, init=init, out_dir=out_dir, newest_init=inits[0])
        received = _received_bytes() - received_before
        print(json.dumps(outcome), flush=True)
        if outcome["status"] == "written":
            break
    else:
        print("no complete run among the newest five", flush=True)
        sys.exit(1)
    path = out_dir / f"{outcome['init']}.zarr"
    disk = _directory_bytes(path=path)
    group = zarr.open_group(path, mode="r")
    stats: dict[str, VariableStats] = json.loads(str(group.attrs["variable_stats"]))
    print(f"run {outcome['init']}: wall {outcome['seconds']:.1f} s", flush=True)
    print(f"received (system-wide) {received / 1e6:.1f} MB; on disk {disk / 1e6:.2f} MB")
    for name in VARIABLES:
        array = group[name]
        shape = array.shape if isinstance(array, zarr.Array) else None
        print(f"  {name}: shape {shape}, {stats[name]}")
    seconds_parallel = all_inits * outcome["seconds"] / workers
    seconds_link = all_inits * received / LINK_RATE_BYTES_PER_S
    print(
        f"extrapolated to {all_inits} runs: transfer {all_inits * received / 1e12:.2f} TB, "
        f"disk {all_inits * disk / 1e9:.1f} GB, time {seconds_parallel / 3600:.1f} h at "
        f"{workers} workers if each keeps this run's pace, {seconds_link / 3600:.1f} h if the "
        "600 Mbps link is the limit (the larger of the two applies)",
        flush=True,
    )
    write_notes(
        out_dir=out_dir,
        summary=summarise_written(out_dir=out_dir, labels=[outcome["init"]]),
        missing={},
    )


def run_all(
    *, dataset: xr.Dataset, out_dir: Path, inits: list[np.datetime64], workers: int
) -> None:
    """Fetch every run not yet on disk, newest first, then write the notes.

    The script exits non-zero when a run failed or the disk floor stopped the download.
    """
    store_newest = np.datetime64(dataset.init_time.values.max(), "ns")
    missing_path = out_dir / "missing_inits.json"
    missing: dict[str, str] = json.loads(missing_path.read_text()) if missing_path.exists() else {}
    labels = [_init_label(init=init) for init in inits]
    todo = [init for init in inits if not (out_dir / f"{_init_label(init=init)}.zarr").exists()]
    print(f"{len(inits)} runs requested, {len(todo)} to fetch", flush=True)
    failed: list[str] = []
    disk_stop = False
    pending_inits = iter(todo)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        in_flight: dict[Future[InitOutcome], str] = {}

        def _submit_next() -> None:
            init = next(pending_inits, None)
            if init is not None:
                future = executor.submit(
                    process_init,
                    dataset=dataset,
                    init=init,
                    out_dir=out_dir,
                    newest_init=store_newest,
                )
                in_flight[future] = _init_label(init=init)

        for _ in range(workers):
            _submit_next()
        while in_flight:
            done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
            for future in done:
                label = in_flight.pop(future)
                try:
                    outcome = future.result()
                except Exception:  # noqa: BLE001 - any error fails only this run
                    print(f"{label}: FAILED", flush=True)
                    traceback.print_exc()
                    failed.append(label)
                    continue
                if outcome["status"] == "written":
                    missing.pop(label, None)
                else:
                    missing[label] = outcome["status"]
                _write_json(payload=missing, path=missing_path)
                print(
                    f"{label}: {outcome['status']} in {outcome['seconds']:.0f} s, "
                    f"unexpected NaN {outcome['unexpected_nan']}",
                    flush=True,
                )
                if free_bytes(path=out_dir) < MIN_FREE_BYTES:
                    disk_stop = True
            if not disk_stop:
                for _ in range(workers - len(in_flight)):
                    _submit_next()
    write_notes(
        out_dir=out_dir, summary=summarise_written(out_dir=out_dir, labels=labels), missing=missing
    )
    if disk_stop:
        print(
            f"STOP: free space fell below the {MIN_FREE_BYTES / 1e9:.0f} GB floor; the runs in "
            "flight were finished and no more were started",
            flush=True,
        )
    if failed:
        print(f"Failed runs: {failed}", flush=True)
    if disk_stop or failed:
        sys.exit(1)


def main() -> None:
    """Parse the flags, check the disk and the store, and run the measurement or the download."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--out-dir", type=Path, default=ENS_DIR)
    parser.add_argument("--measure-one", action="store_true")
    parser.add_argument("--start", type=date.fromisoformat, default=FIRST_INIT)
    parser.add_argument("--end", type=date.fromisoformat, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = (out_dir / ".lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"STOP: another download already holds {out_dir / '.lock'}")
    print(f"{_check_disk(out_dir=out_dir) / 1e9:.0f} GB free", flush=True)
    dataset = open_store()
    check_store(dataset=dataset)
    inits = init_times(dataset=dataset, start=args.start, end=args.end)
    if not inits:
        print("no run in the requested range", flush=True)
        sys.exit(1)
    if args.measure_one:
        every_init = init_times(dataset=dataset, start=FIRST_INIT, end=None)
        run_measure_one(
            dataset=dataset,
            out_dir=out_dir,
            inits=inits,
            all_inits=len(every_init),
            workers=args.workers,
        )
        return
    run_all(dataset=dataset, out_dir=out_dir, inits=inits, workers=args.workers)


if __name__ == "__main__":
    main()
