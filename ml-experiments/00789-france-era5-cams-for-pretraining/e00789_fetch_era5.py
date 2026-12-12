r"""Download ERA5 hourly fields over France and a margin, from 2015-01-01 to the newest day.

Experiment 789 needs the 8 weather variables that the K1 demand network reads from the ECMWF ENS
forecasts (2 m temperature, 2 m dew point, downward short-wave and long-wave radiation at the
surface, the two 10 m wind components, total precipitation, and the 925 hPa temperature), plus
total cloud cover. The Climate Data Store (CDS) crops each request to `AREA_NORTH_WEST_SOUTH_EAST`
on the server, so only the box is downloaded.

**The requests, and why each is the size it is.** A request holds one half-year and at most 4
variables of one kind, because the store counts 6 fields per variable-hour and refuses a request
above 121,000 fields (`studies/weather_downloads/era5_solar_variables.py` measured the factor).
Accumulated fields (`ssrd`, `strd`, `tp`) go in separate requests from instantaneous fields, because
the store keeps them under different step types. ERA5 hourly accumulations cover the hour that ends
at the stamp, so no de-accumulation is needed; `e00789_validate.py` checks the convention against
solar geometry instead of assuming it.

**Checkpointing.** Each request's archive is parsed into one Parquet file per variable under
`era5/chunks/<variable>/<first month>.parquet`, written to a `.partial` name and renamed. A request
whose Parquet files all exist is skipped, and the archive is deleted after parsing. A failed request
is logged and the others carry on; the script exits non-zero if any failed.

Run it with the repository root as the working directory:

    PYTHONPATH=studies/weather_downloads:ml-experiments/00789-france-era5-cams-for-pretraining \\
      uv run --no-sync --with cdsapi --with netCDF4 python \\
      ml-experiments/00789-france-era5-cams-for-pretraining/e00789_fetch_era5.py \\
      [--plan | --pilot | --max-requests N]
"""

import argparse
import concurrent.futures
import datetime
import json
import logging
import signal
import time
import zipfile
from pathlib import Path
from typing import Final, NamedTuple

import e00789_common as common
import numpy as np
import polars as pl
import xarray as xr
from era5_solar_variables import dataset_to_frames, retrieve_with_cleanup  # ty: ignore[import-not-found]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
_LOG: Final[logging.Logger] = logging.getLogger("e00789_fetch_era5")

SINGLE_LEVELS: Final[str] = "reanalysis-era5-single-levels"
PRESSURE_LEVELS: Final[str] = "reanalysis-era5-pressure-levels"
CHUNK_DIR: Final[Path] = common.ERA5_DIR / "chunks"
RECORD_DIR: Final[Path] = common.ERA5_DIR / "records"
FIELD_LIMIT: Final[int] = 121_000
FIELDS_PER_VARIABLE_HOUR: Final[int] = 6
MAX_CONCURRENT_REQUESTS: Final[int] = 2


class Variable(NamedTuple):
    """One ERA5 variable.

    Attributes:
        short_name: The netCDF variable name, also the folder name under `chunks/`.
        cds_name: The CDS request name.
        dataset: The CDS dataset that serves it.
        kind: `instantaneous` or `accumulation` (the hour ending at the stamp).
        units: The unit the CDS documents.
        minimum: The lowest physical value in `units`, or None.
        maximum: The highest physical value in `units`, or None.
    """

    short_name: str
    cds_name: str
    dataset: str
    kind: str
    units: str
    minimum: float | None
    maximum: float | None


VARIABLES: Final[tuple[Variable, ...]] = (
    Variable("t2m", "2m_temperature", SINGLE_LEVELS, "instantaneous", "K", 220.0, 330.0),
    Variable("d2m", "2m_dewpoint_temperature", SINGLE_LEVELS, "instantaneous", "K", 210.0, 320.0),
    Variable("u10", "10m_u_component_of_wind", SINGLE_LEVELS, "instantaneous", "m s**-1", -60, 60),
    Variable("v10", "10m_v_component_of_wind", SINGLE_LEVELS, "instantaneous", "m s**-1", -60, 60),
    Variable("tcc", "total_cloud_cover", SINGLE_LEVELS, "instantaneous", "(0 - 1)", 0.0, 1.0),
    Variable(
        "ssrd",
        "surface_solar_radiation_downwards",
        SINGLE_LEVELS,
        "accumulation",
        "J m**-2",
        0.0,
        4.0e6,
    ),
    Variable(
        "strd",
        "surface_thermal_radiation_downwards",
        SINGLE_LEVELS,
        "accumulation",
        "J m**-2",
        2.0e5,
        2.0e6,
    ),
    Variable("tp", "total_precipitation", SINGLE_LEVELS, "accumulation", "m", 0.0, 0.2),
    Variable("t925", "temperature", PRESSURE_LEVELS, "instantaneous", "K", 230.0, 325.0),
)
BY_NAME: Final[dict[str, Variable]] = {v.short_name: v for v in VARIABLES}
"""`t925` is the 925 hPa temperature; the CDS file calls its netCDF variable `t`."""
NETCDF_NAME: Final[dict[str, str]] = {"t925": "t"}

GROUPS: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("instant_a", ("t2m", "d2m", "u10", "v10")),
    ("instant_b", ("tcc",)),
    ("accumulation", ("ssrd", "strd", "tp")),
    ("pressure", ("t925",)),
)
"""The variables of each request group. Each group is requested separately for each half-year."""


class Chunk(NamedTuple):
    """One request: a group's variables over one half-year.

    Attributes:
        group: The group name from `GROUPS`.
        variables: The short names requested.
        first: The first date requested.
        last: The last date requested, inclusive. The request names every day of every month that
            holds a date in `[first, last]`, so the range is whole months or lies inside one
            month; `plan_chunks` splits the newest half-year to keep it so.
    """

    group: str
    variables: tuple[str, ...]
    first: datetime.date
    last: datetime.date

    @property
    def label(self) -> str:
        """A name unique to the request, such as `accumulation_2015-01-01_to_2015-06-30`."""
        return f"{self.group}_{self.first.isoformat()}_to_{self.last.isoformat()}"

    @property
    def dataset(self) -> str:
        """The CDS dataset id of the group's variables."""
        return BY_NAME[self.variables[0]].dataset

    @property
    def n_hours(self) -> int:
        """The hours the request should return."""
        return ((self.last - self.first).days + 1) * 24

    def chunk_path(self, *, variable: str) -> Path:
        """Return where one variable's rows of the request are stored."""
        return CHUNK_DIR / variable / f"{self.first.isoformat()}_to_{self.last.isoformat()}.parquet"


def _month_end(*, day: datetime.date) -> datetime.date:
    """Return the last day of the month that holds `day`."""
    return (day.replace(day=28) + datetime.timedelta(days=4)).replace(day=1) - datetime.timedelta(
        days=1
    )


def plan_chunks() -> list[Chunk]:
    """List every request from `FIRST_DATE` to `LAST_DATE`, half-year by half-year.

    Returns:
        Requests ordered by half-year, then group. Every request starts and ends inside one
        calendar half-year, so none spans a year boundary. A half-year that ends before its last
        month is complete is split into the whole months and the part month, because a request
        lists months and days separately and would otherwise ask for days that do not exist yet.
    """
    chunks: list[Chunk] = []
    for year in range(common.FIRST_DATE.year, common.LAST_DATE.year + 1):
        for first_month in (1, 7):
            first = max(datetime.date(year, first_month, 1), common.FIRST_DATE)
            half_end = _month_end(day=datetime.date(year, first_month + 5, 1))
            last = min(half_end, common.LAST_DATE)
            if first > last:
                continue
            ranges = [(first, last)]
            if last != _month_end(day=last):
                part_first = last.replace(day=1)
                ranges = [(first, part_first - datetime.timedelta(days=1)), (part_first, last)]
                ranges = [r for r in ranges if r[0] <= r[1]]
            for range_first, range_last in ranges:
                for group, variables in GROUPS:
                    chunks.append(Chunk(group, variables, range_first, range_last))
    return chunks


def request_body(*, chunk: Chunk) -> dict[str, object]:
    """Return the CDS request body for one request.

    Args:
        chunk: The request.

    Returns:
        The body for `ecmwf.datastores.Client.submit`. Only the months and days that the request
        names are listed, so a request never asks for a day outside `[first, last]`.
    """
    days = [
        chunk.first + datetime.timedelta(days=i) for i in range((chunk.last - chunk.first).days + 1)
    ]
    body: dict[str, object] = {
        "product_type": ["reanalysis"],
        "variable": [BY_NAME[name].cds_name for name in chunk.variables],
        "year": sorted({f"{d.year}" for d in days}),
        "month": sorted({f"{d.month:02d}" for d in days}),
        "day": sorted({f"{d.day:02d}" for d in days}),
        "time": [f"{hour:02d}:00" for hour in range(24)],
        "area": list(common.AREA_NORTH_WEST_SOUTH_EAST),
        "data_format": "netcdf",
        "download_format": "zip",
    }
    if chunk.dataset == PRESSURE_LEVELS:
        body["pressure_level"] = ["925"]
    return body


def expected_cost(*, chunk: Chunk) -> int:
    """Return the store's field count for a request (6 fields per variable-hour, measured)."""
    return chunk.n_hours * len(chunk.variables) * FIELDS_PER_VARIABLE_HOUR


def _credentials() -> tuple[str, str]:
    """Read the Copernicus URL and key from `~/.cdsapirc`; the key is never logged."""
    values: dict[str, str] = {}
    for line in Path.home().joinpath(".cdsapirc").read_text().splitlines():
        name, _, value = line.partition(":")
        values[name.strip()] = value.strip()
    return values["url"], values["key"]


def _raise_keyboard_interrupt(signum: int, frame: object) -> None:
    """Turn `SIGTERM` into `KeyboardInterrupt`, so the running job is deleted on the way out."""
    raise KeyboardInterrupt


def _parse(*, archive: Path, chunk: Chunk) -> dict[str, pl.DataFrame]:
    """Unpack an archive and return one tidy frame per requested variable, in `short_name` keys."""
    scratch = common.SCRATCH_DIR / chunk.label
    scratch.mkdir(parents=True, exist_ok=True)
    members: list[Path] = []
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
                if "pressure_level" in dataset.dims:
                    dataset = dataset.squeeze("pressure_level", drop=True)  # noqa: PLW2901
                parsed = dataset_to_frames(dataset=dataset, has_expver=True)
        finally:
            if member != archive:
                member.unlink(missing_ok=True)
        for netcdf_name, frame in parsed.frames.items():
            short = next((s for s in chunk.variables if NETCDF_NAME.get(s, s) == netcdf_name), None)
            if short is None:
                msg = f"{chunk.label}: unexpected variable {netcdf_name} in the archive"
                raise ValueError(msg)
            frames[short] = frame
    if set(frames) != set(chunk.variables):
        msg = f"{chunk.label}: got {sorted(frames)}, expected {sorted(chunk.variables)}"
        raise ValueError(msg)
    return frames


def check_frame(*, frame: pl.DataFrame, variable: Variable, chunk: Chunk) -> dict[str, object]:
    """Check one variable's rows of one request and return the record; raise on a hard failure.

    Args:
        frame: The tidy frame (`time`, `latitude`, `longitude`, `value`, `expver`).
        variable: The variable.
        chunk: The request it came from.

    Returns:
        Row and hour counts, NaN count, minimum, maximum, and `expver` counts.

    Raises:
        ValueError: If the rows, hours, cells, or duplicates differ from what the request implies,
            or a value lies outside the physical limits.
    """
    expected_rows = chunk.n_hours * common.CELLS_PER_HOUR
    problems: list[str] = []
    if frame.height != expected_rows:
        problems.append(f"{frame.height} rows, expected {expected_rows}")
    hours = frame["time"].n_unique()
    if hours != chunk.n_hours:
        problems.append(f"{hours} hours, expected {chunk.n_hours}")
    start = datetime.datetime.combine(chunk.first, datetime.time(), tzinfo=datetime.UTC)
    end = datetime.datetime.combine(chunk.last, datetime.time(23), tzinfo=datetime.UTC)
    if (frame["time"].min(), frame["time"].max()) != (start, end):
        problems.append(
            f"time spans {frame['time'].min()} to {frame['time'].max()}, not {start} to {end}"
        )
    duplicates = int(
        frame.select(pl.struct("time", "latitude", "longitude").is_duplicated().sum()).item()
    )
    if duplicates:
        problems.append(f"{duplicates} duplicate keys")
    cells = frame.select("latitude", "longitude").unique()
    if cells.height != common.CELLS_PER_HOUR:
        problems.append(f"{cells.height} cells, expected {common.CELLS_PER_HOUR}")
    else:
        lats = sorted(cells["latitude"].unique().to_list(), reverse=True)
        lons = sorted(cells["longitude"].unique().to_list())
        if not (
            np.allclose(lats, common.ERA5_LATITUDES) and np.allclose(lons, common.ERA5_LONGITUDES)
        ):
            problems.append("the cell coordinates differ from the requested box")
    values = frame["value"].to_numpy()
    nans = int(np.isnan(values).sum())
    if nans:
        problems.append(f"{nans} NaN values")
    minimum = float(np.nanmin(values)) if nans < len(values) else None
    maximum = float(np.nanmax(values)) if nans < len(values) else None
    tolerance = 1e-5 * max(abs(maximum or 0.0), 1.0)
    if (
        variable.minimum is not None
        and minimum is not None
        and minimum < variable.minimum - tolerance
    ):
        problems.append(f"minimum {minimum} below {variable.minimum}")
    if (
        variable.maximum is not None
        and maximum is not None
        and maximum > variable.maximum + tolerance
    ):
        problems.append(f"maximum {maximum} above {variable.maximum}")
    if problems:
        msg = f"{chunk.label} {variable.short_name}: " + "; ".join(problems)
        raise ValueError(msg)
    return {
        "variable": variable.short_name,
        "rows": frame.height,
        "hours": hours,
        "nan_values": nans,
        "minimum": minimum,
        "maximum": maximum,
        "expver_hours": {
            row["expver"]: row["n"]
            for row in frame.select("time", "expver")
            .unique()
            .group_by("expver")
            .agg(pl.len().alias("n"))
            .to_dicts()
        },
    }


def run_chunk(*, chunk: Chunk) -> dict[str, object]:
    """Fetch, parse, check, and store one request, unless every Parquet file already exists.

    Args:
        chunk: The request.

    Returns:
        The request's record: seconds, size, and each variable's check record.
    """
    if all(chunk.chunk_path(variable=name).exists() for name in chunk.variables):
        return {"label": chunk.label, "skipped": True}
    from ecmwf.datastores import Client  # ty: ignore[import-not-found]  # `--with cdsapi` only

    started = time.monotonic()
    url, key = _credentials()
    common.SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    archive = common.SCRATCH_DIR / f"{chunk.label}.zip"
    archive.unlink(missing_ok=True)
    retrieve_with_cleanup(
        client=Client(url=url, key=key, progress=False),
        collection=chunk.dataset,
        request=request_body(chunk=chunk),
        destination=archive,
        log=lambda message: _LOG.info("%s: %s", chunk.label, message),
    )
    waited = time.monotonic() - started
    size = archive.stat().st_size
    frames = _parse(archive=archive, chunk=chunk)
    records = []
    for name, frame in frames.items():
        frame = frame.sort("time", "latitude", "longitude", descending=[False, True, False])  # noqa: PLW2901
        records.append(check_frame(frame=frame, variable=BY_NAME[name], chunk=chunk))
        path = chunk.chunk_path(variable=name)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".parquet.partial")
        frame.write_parquet(partial, compression="zstd")
        partial.rename(path)
    archive.unlink(missing_ok=True)
    record = {
        "label": chunk.label,
        "skipped": False,
        "request_seconds": round(waited),
        "archive_bytes": size,
        "total_seconds": round(time.monotonic() - started),
        "variables": records,
    }
    RECORD_DIR.mkdir(parents=True, exist_ok=True)
    (RECORD_DIR / f"{chunk.label}.json").write_text(json.dumps(record, indent=2))
    _LOG.info(
        "%s done in %.0f s, archive %.1f MB", chunk.label, record["total_seconds"], size / 1e6
    )
    return record


def main() -> None:
    """Parse the command line and run the plan, the pilot, or the fetch."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true", help="Print the requests and stop.")
    parser.add_argument(
        "--pilot", action="store_true", help="Fetch the first request of each group only."
    )
    parser.add_argument("--max-requests", type=int, default=None)
    args = parser.parse_args()
    chunks = plan_chunks()
    too_big = [c.label for c in chunks if expected_cost(chunk=c) > FIELD_LIMIT]
    if too_big:
        raise SystemExit(f"requests above the field limit: {too_big}")
    if args.plan:
        for chunk in chunks:
            print(chunk.label, chunk.first, chunk.last, expected_cost(chunk=chunk))
        print(len(chunks), "requests")
        print(json.dumps(request_body(chunk=chunks[0])))
        return
    if args.pilot:
        chunks = [next(c for c in chunks if c.group == group) for group, _ in GROUPS]
    if args.max_requests is not None:
        chunks = chunks[: args.max_requests]
    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    failures: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_REQUESTS) as pool:
        futures = {pool.submit(run_chunk, chunk=c): c for c in chunks}
        for future in concurrent.futures.as_completed(futures):
            chunk = futures[future]
            try:
                future.result()
            except Exception:  # noqa: BLE001  # one failed request must not stop the others
                _LOG.exception("=== FAILED %s", chunk.label)
                failures.append(chunk.label)
    if failures:
        raise SystemExit(f"FAILED: {failures}")


if __name__ == "__main__":
    main()
