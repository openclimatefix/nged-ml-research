r"""Download 15-minute CAMS irradiance at about 90 points over France, from 2015-01-01.

Experiment 789 pairs ERA5 with satellite-derived irradiance (CAMS Radiation Service, dataset
`cams-solar-radiation-timeseries` of the Atmosphere Data Store, ADS) at a 15-minute step, as the
maintainer prefers for all new CAMS work. The service serves one location per request, so the
script requests one point at a time. The points are the weighted positions of 1-degree blocks of
experiment 778's population-weighted cells (`e00789_common.cams_points`), so each series' point
weights sum to 1.

**The service publishes irradiation in Wh per square metre summed over each 15-minute step, so a
value times 4 is the mean flux in W per square metre.** Each row's `Observation period` names the
step's start and end. The script keeps the end, which is the period-ending convention ERA5 uses.

Each point is requested `CHUNK_YEARS` calendar years at a time, two requests at a time (the ADS
queues an account's jobs). A chunk whose raw CSV exists is skipped, so a crashed run resumes where
it stopped. The raw CSVs keep the service's commented header, because the coordinates are public
(the points are populated places of France, not a metered generator).

Output under `cams15/` of the experiment's data folder: raw CSVs under `raw/`, one Parquet file
per point under `points/`, `cams_points.parquet` (the point table), and the combined
`cams15_all_points.parquet`.

    uv run --no-sync --with cdsapi python \\
      ml-experiments/00789-france-era5-cams-for-pretraining/e00789_fetch_cams15.py \\
      [--plan | --first-only | --max-requests N]
"""

import argparse
import concurrent.futures
import datetime
import logging
import time
from pathlib import Path
from typing import Final, NamedTuple

import e00789_common as common
import polars as pl

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
_LOG: Final[logging.Logger] = logging.getLogger("e00789_fetch_cams15")
for _name in ("cdsapi", "ecmwf.datastores"):
    logging.getLogger(_name).setLevel(logging.WARNING)

ADS_URL: Final[str] = "https://ads.atmosphere.copernicus.eu/api"
DATASET: Final[str] = "cams-solar-radiation-timeseries"
RAW_DIR: Final[Path] = common.CAMS_DIR / "raw"
POINT_DIR: Final[Path] = common.CAMS_DIR / "points"
CHUNK_YEARS: Final[int] = 6
MAX_CONCURRENT_REQUESTS: Final[int] = 2
RETRY_WAITS_SECONDS: Final[tuple[int, ...]] = (60, 300, 900)
STEPS_PER_DAY: Final[int] = 24 * 60 // common.CAMS_STEP_MINUTES
WH_PER_STEP_TO_W: Final[float] = 60 / common.CAMS_STEP_MINUTES

COLUMN_NAMES: Final[tuple[str, ...]] = (
    "observation_period",
    "toa_wh_m2",
    "clear_sky_ghi_wh_m2",
    "clear_sky_bhi_wh_m2",
    "clear_sky_dhi_wh_m2",
    "clear_sky_bni_wh_m2",
    "ghi_wh_m2",
    "bhi_wh_m2",
    "dhi_wh_m2",
    "bni_wh_m2",
    "reliability",
)
"""The 11 columns the service writes, in order, under its commented header."""
FLUX_COLUMNS: Final[tuple[str, ...]] = tuple(c for c in COLUMN_NAMES[1:-1])


class PointChunk(NamedTuple):
    """One download: a point and a date range.

    Attributes:
        point_id: The point's label, `P001` and so on.
        latitude: The point's latitude in degrees, to 0.01.
        longitude: The point's longitude in degrees, to 0.01.
        first: The first date requested.
        last: The last date requested, inclusive.
    """

    point_id: str
    latitude: float
    longitude: float
    first: datetime.date
    last: datetime.date

    @property
    def path(self) -> Path:
        """Where the raw CSV lands."""
        return RAW_DIR / f"{self.point_id}_{self.first.isoformat()}_to_{self.last.isoformat()}.csv"

    @property
    def n_rows(self) -> int:
        """The 15-minute rows the request should return."""
        return ((self.last - self.first).days + 1) * STEPS_PER_DAY


def date_chunks() -> list[tuple[datetime.date, datetime.date]]:
    """Return `(first, last)` for each download block of calendar years, up to `LAST_DATE`.

    The blocks of 2015 onwards are the same whatever `FIRST_DATE` is, so an extension to earlier
    years adds one block (`FIRST_DATE` to 2014-12-31) and leaves the others' raw files valid.
    """
    chunks = []
    year = 2015
    while year <= common.LAST_DATE.year:
        last_year = min(year + CHUNK_YEARS - 1, common.LAST_DATE.year)
        chunks.append(
            (datetime.date(year, 1, 1), min(datetime.date(last_year, 12, 31), common.LAST_DATE))
        )
        year = last_year + 1
    if common.FIRST_DATE < datetime.date(2015, 1, 1):
        chunks.insert(0, (common.FIRST_DATE, datetime.date(2014, 12, 31)))
    return chunks


def point_table() -> pl.DataFrame:
    """Return one row per CAMS point: `point_id`, `latitude`, `longitude`, and its FR weight."""
    points = common.cams_points(weights=common.load_cell_weights())
    return (
        points.filter(pl.col("series_id") == "FR")
        .select("point_id", "latitude", "longitude", pl.col("weight").alias("fr_weight"))
        .sort("point_id")
    )


def build_chunks(*, points: pl.DataFrame) -> list[PointChunk]:
    """Return one chunk per date range per point, oldest range first so a partial run is usable."""
    return [
        PointChunk(row["point_id"], row["latitude"], row["longitude"], first, last)
        for first, last in date_chunks()
        for row in points.to_dicts()
    ]


def request_body(*, chunk: PointChunk) -> dict[str, object]:
    """Return the ADS request body for one chunk: all-sky irradiation at a 15-minute step."""
    return {
        "sky_type": "observed_cloud",
        "location": {"latitude": chunk.latitude, "longitude": chunk.longitude},
        "altitude": ["-999."],
        "date": [f"{chunk.first.isoformat()}/{chunk.last.isoformat()}"],
        "time_step": "15minute",
        "time_reference": "universal_time",
        "data_format": "csv",
    }


def _api_key() -> str:
    """Return the Copernicus key from `~/.cdsapirc`; it is never logged."""
    for line in Path.home().joinpath(".cdsapirc").read_text().splitlines():
        if line.startswith("key:"):
            return line.split(":", 1)[1].strip()
    msg = "no key found in ~/.cdsapirc"
    raise RuntimeError(msg)


def read_chunk(*, path: Path) -> pl.DataFrame:
    """Parse one raw CSV into 15-minute rows with fluxes in W per square metre.

    Args:
        path: The raw CSV.

    Returns:
        `time` (UTC, the end of each 15-minute period), the flux columns of `COLUMN_NAMES` renamed
        from `*_wh_m2` to `*_w_m2` and multiplied by 4, and `reliability`. The service's missing
        marker (a negative value or `nan`) becomes null.

    Raises:
        ValueError: If any period is not 15 minutes long.
    """
    frame = pl.read_csv(
        path,
        separator=";",
        comment_prefix="#",
        has_header=False,
        new_columns=list(COLUMN_NAMES),
        schema_overrides=dict.fromkeys(COLUMN_NAMES[1:], pl.Float64),
    )
    ends = pl.col("observation_period").str.split("/")
    parse = "%Y-%m-%dT%H:%M:%S%.f"
    lengths = frame.select(
        (ends.list.last().str.to_datetime(parse) - ends.list.first().str.to_datetime(parse))
        .dt.total_minutes()
        .unique()
    )["observation_period"].to_list()
    if lengths != [common.CAMS_STEP_MINUTES]:
        msg = f"{path.name}: periods are not all {common.CAMS_STEP_MINUTES} minutes: {lengths}"
        raise ValueError(msg)
    fluxes = {
        column.replace("_wh_m2", "_w_m2"): pl.when(pl.col(column).fill_nan(None) < 0)
        .then(None)
        .otherwise(pl.col(column).fill_nan(None) * WH_PER_STEP_TO_W)
        .cast(pl.Float32)
        for column in FLUX_COLUMNS
    }
    return frame.select(
        time=ends.list.last().str.to_datetime(parse).dt.replace_time_zone("UTC"),
        **fluxes,
        reliability=pl.col("reliability").fill_nan(None).cast(pl.Float32),
    )


def fetch_one(*, chunk: PointChunk) -> Path:
    """Download one chunk with retries, skipping the request if its raw CSV already exists.

    Args:
        chunk: The point and the dates.

    Returns:
        The path of the raw CSV.

    Raises:
        RuntimeError: If every attempt fails.
    """
    if chunk.path.exists() and chunk.path.stat().st_size > 0:
        return chunk.path
    import cdsapi  # ty: ignore[import-not-found]  # `uv run --with cdsapi` only

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client(url=ADS_URL, key=_api_key(), quiet=True)
    partial = chunk.path.with_suffix(".csv.partial")
    label = f"{chunk.point_id} {chunk.first}/{chunk.last}"
    for attempt in range(len(RETRY_WAITS_SECONDS) + 1):
        partial.unlink(missing_ok=True)
        started = time.monotonic()
        try:
            client.retrieve(DATASET, request_body(chunk=chunk), str(partial))
            frame = read_chunk(path=partial)
            if frame.height != chunk.n_rows:
                msg = f"{label}: {frame.height} rows, expected {chunk.n_rows}"
                raise ValueError(msg)  # noqa: TRY301
        except Exception as error:  # noqa: BLE001  # any failure is retried, then raised
            partial.unlink(missing_ok=True)
            _LOG.warning(
                "%s failed (attempt %d): %s %s", label, attempt + 1, type(error).__name__, error
            )
            if attempt == len(RETRY_WAITS_SECONDS):
                msg = f"{label} failed after {attempt + 1} attempts"
                raise RuntimeError(msg) from None
            time.sleep(RETRY_WAITS_SECONDS[attempt])
        else:
            partial.rename(chunk.path)
            _LOG.info("%s done in %.0f s", label, time.monotonic() - started)
            break
    return chunk.path


def main() -> None:
    """Parse the command line and run the plan or the fetch."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plan", action="store_true", help="Print the plan and stop.")
    parser.add_argument("--first-only", action="store_true", help="Fetch one chunk and stop.")
    parser.add_argument("--max-requests", type=int, default=None)
    args = parser.parse_args()
    points = point_table()
    chunks = build_chunks(points=points)
    if args.plan:
        print(f"{points.height} points, {len(date_chunks())} date ranges, {len(chunks)} requests")
        print(date_chunks())
        return
    common.CAMS_DIR.mkdir(parents=True, exist_ok=True)
    points.write_parquet(common.CAMS_DIR / "cams_points.parquet")
    if args.first_only:
        chunks = chunks[:1]
    if args.max_requests is not None:
        chunks = chunks[: args.max_requests]
    failures: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_REQUESTS) as pool:
        futures = {pool.submit(fetch_one, chunk=c): c for c in chunks}
        for future in concurrent.futures.as_completed(futures):
            chunk = futures[future]
            try:
                future.result()
            except Exception:  # noqa: BLE001  # one failed request must not stop the others
                _LOG.exception("=== FAILED %s %s", chunk.point_id, chunk.first)
                failures.append(f"{chunk.point_id} {chunk.first}")
    if failures:
        raise SystemExit(f"FAILED: {failures}")


if __name__ == "__main__":
    main()
