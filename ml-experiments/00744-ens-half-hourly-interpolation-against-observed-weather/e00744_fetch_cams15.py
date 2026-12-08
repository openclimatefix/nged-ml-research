"""Download 15-minute CAMS irradiance at the 6 solar farms and the 22 demand points.

Experiment 744 (choosing how to interpolate each ECMWF ENS weather variable to half-hours) scores
half-hourly irradiance against an observed truth. The hourly CAMS files cannot test anything inside
an hour, so this script fetches the same Atmosphere Data Store (ADS) dataset,
`cams-solar-radiation-timeseries`, at a 15-minute step, for 2019-09-01 to 2026-06-30.

**The points and the request are the hourly fetches' own.** The farms are
`studies.pv_dataset.pv_sites` (labels `A` to `F`), as in `studies/beam_diffuse_split/fetch_cams.py`,
and the demand points are `demand_inputs.series_table` (labels `D1` to `D22`), whose fingerprint is
checked against the one `studies/weather_downloads/fetch_cams_demand_points.py` stored. The request
body differs from the hourly one only in `time_step`. The key comes from `~/.cdsapirc`, the account
that already accepted the CAMS licence.

**No coordinate and no series identifier reaches a written file or a log line.** Rows are keyed by
the anonymous label, and the service's header lines that name the requested location are stripped
from every CSV before it is renamed into place.

**The service publishes irradiation in Wh m⁻² summed over each step, so a 15-minute value is
multiplied by 4 to give the mean flux in W m⁻².** Each row's `Observation period` names the
interval's start and end; the end is kept, as in the hourly files.

Each point is requested one calendar year at a time, with 2024 split at 1 April (252 requests),
three at a time. A chunk whose
raw CSV exists is skipped, so a crashed run resumes where it stopped. Output under
`CAMS_PRODUCT_DIR / fifteen_minute`: raw CSVs under `raw/`, `cams_fifteen_minute.parquet`,
`lineage.json`, and `README.md`.

    PYTHONPATH=studies/weather_downloads:studies/stage1_pilot uv run --no-sync --with cdsapi \
        python ml-experiments/00744-ens-half-hourly-interpolation-against-observed-weather/\
e00744_fetch_cams15.py [--dry-run | --first-only]
"""

import argparse
import concurrent.futures
import datetime
import hashlib
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Final, NamedTuple

import demand_inputs  # ty: ignore[unresolved-import]
import fetch_cams_demand_points as hourly  # ty: ignore[unresolved-import]
import polars as pl
from lineage import write_lineage_note, write_readme  # ty: ignore[unresolved-import]
from studies.pv_dataset import pv_sites
from studies.sources import CAMS_PRODUCT_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
_LOG: Final[logging.Logger] = logging.getLogger("e00744_fetch_cams15")


class _DropClientRecords(logging.Filter):
    """Drop every record from the ADS client libraries.

    The client replays the server's job log at its own severity, and an ADS failure message can echo
    the request body, which holds the coordinates.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        """Return False for a record from `cdsapi`, `ecmwf`, or `datapi`."""
        return not record.name.startswith(("cdsapi", "ecmwf", "datapi"))


for _handler in logging.getLogger().handlers:
    _handler.addFilter(_DropClientRecords())

SCRIPT_PATH: Final[str] = (
    "ml-experiments/00744-ens-half-hourly-interpolation-against-observed-weather/"
    "e00744_fetch_cams15.py"
)
OUTPUT_DIR: Final[Path] = CAMS_PRODUCT_DIR / "fifteen_minute"
RAW_DIR: Final[Path] = OUTPUT_DIR / "raw"
OUTPUT_PATH: Final[Path] = OUTPUT_DIR / "cams_fifteen_minute.parquet"
FINGERPRINT_PATH: Final[Path] = OUTPUT_DIR / ".points_fingerprint"
HOURLY_DEMAND_FINGERPRINT_PATH: Final[Path] = hourly.OUTPUT_DIR / ".series_fingerprint"

FIRST_DATE: Final[datetime.date] = datetime.date(2019, 9, 1)
EXTRA_CHUNK_STARTS: Final[tuple[datetime.date, ...]] = (datetime.date(2024, 4, 1),)
"""Dates where a chunk starts inside a year.

The download first covered 2024-04-01 onwards, so 2024 is split there and the raw files already
fetched for 2024-04-01 to 2024-12-31 keep their names and are not requested again.
"""
LAST_DATE: Final[datetime.date] = datetime.date(2026, 6, 30)
STEP_MINUTES: Final[int] = 15
STEPS_PER_DAY: Final[int] = 24 * 60 // STEP_MINUTES
WH_PER_STEP_TO_W: Final[float] = 60 / STEP_MINUTES
"""Irradiation in Wh m⁻² over one 15-minute step, times 4, is the mean flux in W m⁻²."""
FARM_LABELS: Final[frozenset[str]] = frozenset("ABCDEF")
DEMAND_LABELS: Final[frozenset[str]] = frozenset(f"D{i}" for i in range(1, 23))

OUTPUT_COLUMNS: Final[tuple[str, ...]] = (
    "ghi_w_m2",
    "bhi_w_m2",
    "dhi_direct_w_m2",
    "clear_sky_ghi_w_m2",
)
"""The flux columns, named as in the hourly `beam_diffuse_cams.parquet`."""
SOURCE_COLUMNS: Final[dict[str, str]] = {
    "ghi_w_m2": "ghi_wh_m2",
    "bhi_w_m2": "bhi_wh_m2",
    "dhi_direct_w_m2": "dhi_wh_m2",
    "clear_sky_ghi_w_m2": "clear_sky_ghi_wh_m2",
}
"""Which column of the service's CSV each flux column is read from."""


class PointChunk(NamedTuple):
    """One download: a point and the dates to request for it.

    Attributes:
        site: The anonymous label, `A` to `F` or `D1` to `D22`.
        latitude: Sent to the service and never written.
        longitude: Sent to the service and never written.
        first: The first date requested.
        last: The last date requested, inclusive.
    """

    site: str
    latitude: float
    longitude: float
    first: datetime.date
    last: datetime.date


def date_chunks() -> list[tuple[datetime.date, datetime.date]]:
    """Return `FIRST_DATE` to `LAST_DATE` cut at year boundaries and at `EXTRA_CHUNK_STARTS`."""
    starts = sorted(
        {FIRST_DATE}
        | {datetime.date(year, 1, 1) for year in range(FIRST_DATE.year + 1, LAST_DATE.year + 1)}
        | {start for start in EXTRA_CHUNK_STARTS if FIRST_DATE < start <= LAST_DATE}
    )
    ends = [start - datetime.timedelta(days=1) for start in starts[1:]] + [LAST_DATE]
    return list(zip(starts, ends, strict=True))


def request_body(*, chunk: PointChunk) -> dict[str, object]:
    """Return the request body for one chunk: the hourly fetches' body at a 15-minute step."""
    return {
        "sky_type": "observed_cloud",
        "location": {"latitude": chunk.latitude, "longitude": chunk.longitude},
        "altitude": hourly.UNKNOWN_ALTITUDE,
        "date": [f"{chunk.first.isoformat()}/{chunk.last.isoformat()}"],
        "time_step": "15minute",
        "time_reference": "universal_time",
        "data_format": "csv",
    }


def csv_path(*, chunk: PointChunk) -> Path:
    """Return where one chunk's download lands; the name holds the label and the date range."""
    return (
        RAW_DIR / f"cams15_{chunk.site}_{chunk.first.isoformat()}_to_{chunk.last.isoformat()}.csv"
    )


def expected_rows(*, chunk: PointChunk) -> int:
    """Return how many 15-minute rows one chunk should yield."""
    return ((chunk.last - chunk.first).days + 1) * STEPS_PER_DAY


def load_points() -> pl.DataFrame:
    """Return the 28 points with `site`, `latitude`, and `longitude`, farms first.

    Returns:
        The farm points (A to F) and then the demand points (D1 to D22).

    Raises:
        SystemExit: If the labels are not exactly `A` to `F` and `D1` to `D22`, if a coordinate is
            null, or if the demand points differ from those the hourly demand fetch used. The
            message names no value.
    """
    farms = pv_sites().select("site", "latitude", "longitude").sort("site")
    demand = demand_inputs.series_table().select("site", "latitude", "longitude")
    fingerprint = hashlib.sha256(demand.sort("site").write_csv().encode()).hexdigest()
    if HOURLY_DEMAND_FINGERPRINT_PATH.read_text().strip() != fingerprint:
        msg = "the demand points differ from those the hourly demand fetch used"
        raise SystemExit(msg)
    points = pl.concat([farms, demand])
    if (
        set(points["site"].to_list()) != FARM_LABELS | DEMAND_LABELS
        or points.height != len(FARM_LABELS) + len(DEMAND_LABELS)
        or points.null_count().sum_horizontal().item() != 0
    ):
        msg = "expected 28 points labelled A to F and D1 to D22, with no null coordinate"
        raise SystemExit(msg)
    return points


def build_chunks(*, points: pl.DataFrame) -> list[PointChunk]:
    """Return one chunk per point per date chunk, in point order then date order."""
    return [
        PointChunk(
            site=str(row["site"]),
            latitude=float(row["latitude"]),
            longitude=float(row["longitude"]),
            first=first,
            last=last,
        )
        for row in points.to_dicts()
        for first, last in date_chunks()
    ]


def check_fingerprint(*, points: pl.DataFrame) -> None:
    """Record the points' fingerprint, or raise if the raw files were fetched for other points.

    Args:
        points: The points this run fetches, with `site`, `latitude`, and `longitude`.

    Raises:
        SystemExit: If a stored fingerprint differs from this run's.
    """
    fingerprint = hashlib.sha256(points.sort("site").write_csv().encode()).hexdigest()
    if FINGERPRINT_PATH.exists() and FINGERPRINT_PATH.read_text() != fingerprint:
        msg = "the points differ from those the stored raw files were fetched with"
        raise SystemExit(msg)
    FINGERPRINT_PATH.write_text(fingerprint)


def _api_key() -> str:
    """Return the Copernicus key from `~/.cdsapirc`, or raise if it holds none."""
    for line in Path.home().joinpath(".cdsapirc").read_text().splitlines():
        if line.startswith("key:"):
            return line.split(":", 1)[1].strip()
    msg = "no key found in ~/.cdsapirc"
    raise RuntimeError(msg)


def _git_commit() -> str:
    """Return the repository's current commit hash, or `unknown` if git cannot say."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        ).stdout.strip()
    except OSError, subprocess.CalledProcessError:
        return "unknown"


def _client_message(*args: object, **kwargs: object) -> None:
    """Swallow a message from the ADS client, which can echo the request's coordinates."""
    del args, kwargs


def _verify_download(*, path: Path, chunk: PointChunk) -> None:
    """Strip the location header lines, then raise if any remain or the file holds no data."""
    hourly.strip_coordinates(path=path)
    # `assert_no_coordinates` reads only the latitude and longitude, so `year` is a placeholder.
    hourly.assert_no_coordinates(
        path=path,
        job=hourly.SiteYear(
            site=chunk.site, latitude=chunk.latitude, longitude=chunk.longitude, year=0
        ),
    )


def fetch_one(*, chunk: PointChunk) -> Path:
    """Download one chunk with retries, skipping the request if the file is already there.

    Args:
        chunk: Which point and dates to fetch.

    Returns:
        The path the CSV landed at.

    Raises:
        RuntimeError: If every attempt fails.
    """
    destination = csv_path(chunk=chunk)
    if hourly.is_downloaded(path=destination):
        return destination

    import cdsapi  # ty: ignore[unresolved-import]  # `uv run --with cdsapi` only

    client = cdsapi.Client(
        url=hourly.ADS_URL,
        key=_api_key(),
        quiet=True,
        info_callback=_client_message,
        warning_callback=_client_message,
        error_callback=_client_message,
        debug_callback=_client_message,
    )
    partial = destination.with_suffix(".csv.partial")
    label = f"{chunk.site} {chunk.first}/{chunk.last}"
    for attempt in range(len(hourly.RETRY_WAITS_SECONDS) + 1):
        partial.unlink(missing_ok=True)
        started = time.monotonic()
        try:
            client.retrieve(hourly.DATASET, request_body(chunk=chunk), str(partial))
            _verify_download(path=partial, chunk=chunk)
        except Exception as error:  # noqa: BLE001  # any failure of the remote call is retried, then raised
            partial.unlink(missing_ok=True)
            # The type alone: an ADS error message can echo the request body, which holds the
            # coordinates.
            _LOG.warning("%s: %s", label, type(error).__name__)
            if attempt == len(hourly.RETRY_WAITS_SECONDS):
                msg = f"{label} failed after {attempt + 1} attempts"
                raise RuntimeError(msg) from None
            wait = hourly.RETRY_WAITS_SECONDS[attempt]
            _LOG.warning("%s failed (attempt %d); retrying in %d s", label, attempt + 1, wait)
            time.sleep(wait)
        else:
            partial.rename(destination)
            _LOG.info(
                "%s downloaded in %.0f s, %.2f MB",
                label,
                time.monotonic() - started,
                destination.stat().st_size / 1e6,
            )
            break
    return destination


def read_one(*, chunk: PointChunk) -> pl.DataFrame:
    """Parse one downloaded CSV into the hourly file's columns, at a 15-minute step.

    Args:
        chunk: The chunk whose CSV to read.

    Returns:
        One row per 15 minutes with `site`, `time` (UTC, the end of the period), the four fluxes in
        W m⁻² as `Float64`, and `reliability`. The service's missing-value marker, `nan`, and
        any negative flux become null.

    Raises:
        ValueError: If any observation period is not 15 minutes long.
    """
    frame = pl.read_csv(
        csv_path(chunk=chunk),
        separator=";",
        comment_prefix="#",
        has_header=False,
        new_columns=list(hourly.COLUMN_NAMES),
        schema_overrides=dict.fromkeys(hourly.COLUMN_NAMES[1:], pl.Float64),
    )
    ends = pl.col("observation_period").str.split("/")
    parse = "%Y-%m-%dT%H:%M:%S%.f"
    lengths = frame.select(
        (ends.list.last().str.to_datetime(parse) - ends.list.first().str.to_datetime(parse))
        .dt.total_minutes()
        .unique()
    )["observation_period"].to_list()
    if lengths != [STEP_MINUTES]:
        msg = f"{chunk.site}: observation periods are not all {STEP_MINUTES} minutes: {lengths}"
        raise ValueError(msg)
    fluxes = {
        name: pl.when(pl.col(source).fill_nan(None) < 0)
        .then(None)
        .otherwise(pl.col(source).fill_nan(None) * WH_PER_STEP_TO_W)
        for name, source in SOURCE_COLUMNS.items()
    }
    return frame.select(
        site=pl.lit(chunk.site),
        time=ends.list.last().str.to_datetime(parse).dt.replace_time_zone("UTC"),
        **fluxes,
        reliability=pl.col("reliability").fill_nan(None),
    )


def chunk_row_gaps(*, frame: pl.DataFrame, chunks: list[PointChunk]) -> dict[str, int]:
    """Return rows found minus rows expected for each chunk where that is not zero."""
    gaps: dict[str, int] = {}
    for chunk in chunks:
        start = datetime.datetime.combine(chunk.first, datetime.time(), tzinfo=datetime.UTC)
        end = datetime.datetime.combine(
            chunk.last + datetime.timedelta(days=1), datetime.time(), tzinfo=datetime.UTC
        )
        found = frame.filter(
            pl.col("site") == chunk.site, pl.col("time") > start, pl.col("time") <= end
        ).height
        if found != expected_rows(chunk=chunk):
            gaps[f"{chunk.site} {chunk.first}/{chunk.last}"] = found - expected_rows(chunk=chunk)
    return gaps


def measure_first(*, chunk: PointChunk, n_chunks: int) -> None:
    """Fetch one chunk, print its size and shape, and extrapolate to the whole fetch."""
    started = time.monotonic()
    path = fetch_one(chunk=chunk)
    frame = read_one(chunk=chunk)
    size_mb = path.stat().st_size / 1e6
    _LOG.info(
        "first chunk %s %s/%s: %d rows (expected %d), %.2f MB CSV, %.0f s; "
        "time %s to %s; %d null fluxes",
        chunk.site,
        chunk.first,
        chunk.last,
        frame.height,
        expected_rows(chunk=chunk),
        size_mb,
        time.monotonic() - started,
        frame["time"].min(),
        frame["time"].max(),
        sum(frame[column].null_count() for column in OUTPUT_COLUMNS),
    )
    days = (chunk.last - chunk.first).days + 1
    total_days = (LAST_DATE - FIRST_DATE).days + 1
    _LOG.info(
        "extrapolated raw CSV for %d chunks: about %.0f MB",
        n_chunks,
        size_mb * total_days / days * n_chunks / len(date_chunks()),
    )
    print(frame.head(8))
    print(frame.filter(pl.col("ghi_w_m2") > 0).head(8))


def combine(*, chunks: list[PointChunk]) -> tuple[pl.DataFrame, dict[str, int], dict[str, int]]:
    """Read every chunk's CSV, raise on a duplicate key, and return the frame, nulls, and gaps.

    Args:
        chunks: Every point's date chunks, each with its raw CSV on disk.

    Returns:
        The combined 15-minute frame sorted by site and time; the count of null or NaN values in
        each output column and the reliability flag; and, for each chunk whose row count differs
        from the expected count, rows found minus rows expected.

    Raises:
        RuntimeError: If a (site, time) pair appears more than once across the raw files.
    """
    frame = pl.concat([read_one(chunk=chunk) for chunk in chunks]).sort("site", "time")
    duplicates = frame.height - frame.unique(subset=["site", "time"]).height
    if duplicates:
        msg = f"{duplicates} duplicate (site, time) rows across the raw files"
        raise RuntimeError(msg)
    null_counts = {
        column: frame[column].null_count() + int(frame[column].is_nan().sum())
        for column in (*OUTPUT_COLUMNS, "reliability")
    }
    return frame, null_counts, chunk_row_gaps(frame=frame, chunks=chunks)


def write_notes(
    *,
    frame: pl.DataFrame,
    chunks: list[PointChunk],
    null_counts: dict[str, int],
    gaps: dict[str, int],
    elapsed_seconds: float,
) -> None:
    """Write `lineage.json` and `README.md` from the written frame. No location is written."""
    first_time, last_time = frame["time"].min(), frame["time"].max()
    raw_mb = sum(csv_path(chunk=chunk).stat().st_size for chunk in chunks) / 1e6
    write_lineage_note(
        product_dir=OUTPUT_DIR,
        source_address=hourly.ADS_URL,
        request_description=(
            f"{hourly.DATASET}, observed-cloud sky type, 15-minute step, universal time, CSV, one "
            f"request per point per calendar year (2024 split at 2024-04-01) for {FIRST_DATE} to "
            f"{LAST_DATE}"
        ),
        variables=["ghi", "bhi", "dhi", "clear_sky_ghi", "reliability"],
        extra={
            "dataset": hourly.DATASET,
            "script": SCRIPT_PATH,
            "git_commit": _git_commit(),
            "points": frame["site"].n_unique(),
            "chunks": len(chunks),
            "rows": frame.height,
            "expected_rows": sum(expected_rows(chunk=chunk) for chunk in chunks),
            "first_time_utc": first_time,
            "last_time_utc": last_time,
            "raw_csv_mb": round(raw_mb, 1),
            "parquet_mb": round(OUTPUT_PATH.stat().st_size / 1e6, 1),
            "fetch_and_combine_seconds": round(elapsed_seconds),
            "null_or_nan_counts": null_counts,
            "chunks_with_row_count_gap": gaps,
            "unit_conversion": "Wh m-2 per 15-minute step multiplied by 4 to give W m-2",
        },
    )
    dtypes = {name: str(dtype) for name, dtype in frame.schema.items()}
    write_readme(
        product_dir=OUTPUT_DIR,
        product_name="CAMS solar radiation time-series at 15 minutes, 6 farms and 22 demand points",
        source_web_page=hourly.SOURCE_WEB_PAGE,
        script_path=SCRIPT_PATH,
        lineage_filenames=["lineage.json", "validation.json"],
        columns={
            "site": "Anonymous label: `A` to `F` for the six solar farms (the labels of "
            "`studies.pv_dataset.pv_sites` and the hourly `site_points/` file), `D1` to `D22` for "
            "the demand points (the labels of the hourly `demand_points/` file). Never an "
            f"identifier or a coordinate. `{dtypes['site']}`.",
            "time": "The END of the 15 minutes each value averages over, from "
            f"{first_time} to {last_time}. `{dtypes['time']}`.",
            "ghi_w_m2": "Global horizontal irradiance, W/m², mean over the 15 minutes ending at "
            f"`time`. `{dtypes['ghi_w_m2']}`.",
            "bhi_w_m2": "Beam (direct) horizontal irradiance, W/m², same convention. "
            f"`{dtypes['bhi_w_m2']}`.",
            "dhi_direct_w_m2": "Diffuse horizontal irradiance, W/m², same convention; the name "
            "matches the hourly `beam_diffuse_cams.parquet`, where it marks the service's own "
            f"diffuse value rather than a separation model's. `{dtypes['dhi_direct_w_m2']}`.",
            "clear_sky_ghi_w_m2": "The service's clear-sky global horizontal irradiance, W/m², "
            f"same convention. `{dtypes['clear_sky_ghi_w_m2']}`.",
            "reliability": "The service's reliability flag, from "
            f"{frame['reliability'].min()} to {frame['reliability'].max()} in this file. "
            f"`{dtypes['reliability']}`.",
        },
        missing_value_convention=(
            "The service's missing-value marker, `nan`, and any negative flux are written as "
            f"null. Null or NaN count per column: {null_counts}. A missing 15 minutes would be an "
            f"absent row: {len(gaps)} chunks differ from one row per requested 15 minutes "
            f"({gaps or 'none'})."
        ),
        gotchas=[
            (
                "The service publishes irradiation in Wh/m² summed over each step. The script "
                "multiplies the 15-minute values by 4 to give W/m², so the hourly mean of four "
                "rows is comparable with the hourly files, which need no conversion. The hourly "
                "farm file holds GHI, BHI, DHI, and clear-sky GHI; the hourly demand-point file "
                "holds GHI and clear-sky GHI only, as `Float32`."
            ),
            (
                "The values are `Float64` and unrounded, as in the hourly "
                "`beam_diffuse_cams.parquet`, so a join against that file needs no cast."
            ),
            (
                "The raw CSVs in `raw/` keep the service's units (Wh/m² per 15 minutes) and have "
                "the service's location header lines stripped."
            ),
            (
                "`validation.json`, written by `e00744_validate_cams15.py`, holds the "
                "data-validation checks, including the match of hourly means against the hourly "
                "CAMS files."
            ),
        ],
        external_docs={
            "CAMS solar radiation time-series (Atmosphere Data Store)": hourly.SOURCE_WEB_PAGE,
        },
    )


def main() -> int:
    """Fetch every chunk, then write the tidy frame, `lineage.json`, and `README.md`."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="List the requests and stop.")
    mode.add_argument("--first-only", action="store_true", help="Fetch and measure one chunk.")
    args = parser.parse_args()
    started = time.monotonic()
    points = load_points()
    chunks = build_chunks(points=points)
    _LOG.info("%d chunks for %d points", len(chunks), points.height)
    if args.dry_run:
        for chunk in chunks:
            state = (
                "skip (downloaded)"
                if hourly.is_downloaded(path=csv_path(chunk=chunk))
                else "request"
            )
            _LOG.info("%s %s %s/%s", state, chunk.site, chunk.first, chunk.last)
        return 0
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    check_fingerprint(points=points)
    if args.first_only:
        measure_first(chunk=chunks[0], n_chunks=len(chunks))
        return 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=hourly.MAX_CONCURRENT_REQUESTS) as pool:
        futures = {pool.submit(fetch_one, chunk=chunk): chunk for chunk in chunks}
        failed: list[str] = []
        try:
            for done, future in enumerate(concurrent.futures.as_completed(futures), start=1):
                try:
                    future.result()
                except RuntimeError:
                    chunk = futures[future]
                    failed.append(f"{chunk.site} {chunk.first}/{chunk.last}")
                _LOG.info("%d of %d chunks done, %d failed", done, len(chunks), len(failed))
        except KeyboardInterrupt:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    if failed:
        _LOG.error("%d chunks failed; re-run to retry them: %s", len(failed), failed)
        return 1
    frame, null_counts, gaps = combine(chunks=chunks)
    for key, difference in gaps.items():
        _LOG.warning("chunk %s has %+d rows against one per requested 15 minutes", key, difference)
    partial = OUTPUT_PATH.with_suffix(".parquet.partial")
    frame.write_parquet(partial)
    partial.rename(OUTPUT_PATH)
    write_notes(
        frame=frame,
        chunks=chunks,
        null_counts=null_counts,
        gaps=gaps,
        elapsed_seconds=time.monotonic() - started,
    )
    _LOG.info(
        "wrote %d rows covering %s to %s", frame.height, frame["time"].min(), frame["time"].max()
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
