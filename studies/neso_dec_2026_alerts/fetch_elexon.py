r"""Download the public Elexon and Open-Meteo inputs of the December 2026 supply-alerts study.

The plan is in `PLAN.md`. Everything this script reads is public and needs no key.

Run all sources, or name some:

    uv run python studies/neso_dec_2026_alerts/fetch_elexon.py --measure
    uv run python studies/neso_dec_2026_alerts/fetch_elexon.py
    uv run python studies/neso_dec_2026_alerts/fetch_elexon.py --only NDF WINDFOR temperature

`--measure` fetches one chunk of every source, prints its size, and extrapolates the whole
download. Run it before the full download.

**Elexon (the Balancing Mechanism Reporting Service, BMRS) Insights API.** Each source gets a
folder `raw/<name>/` under `data/studies/neso_dec_2026_alerts/`, holding one parquet file per
request chunk. A chunk is written (to a `.partial` file, then renamed) as soon as it arrives, so a
crash costs one chunk and a re-run fetches only the missing chunks. Requests retry with
exponential backoff on HTTP 429, 5xx, and network errors, and every worker waits after each
request. A chunk that ends within `RECENT_LAG` of now is neither fetched nor cached, because the
API answers HTTP 200 with an empty list for data it has not published yet. Re-run the script
later to fetch such a chunk.

The window of each source (except REMIT) is every day from 1 November to the end of February in
the winters 2023/24, 2024/25, and 2025/26, plus 1 November to 12 December 2026, widened by a lead
(so that the forecasts published up to three days before a day are included) and a trail of one
day. Forecast
sources are chunked by publish time and outturn sources by settlement date or publish time, in
chunks no longer than the API's own limit for the endpoint (1 day for `NDF`, `TSDF`, and `MELNGC`,
12 hours for `LOLPDRM`, 7 days for `AGWS` and `OCNMFD`).

**REMIT.** The unavailability messages are listed by event time over 1 November to 12 December
2026 only (`/remit/list/by-event`, at most 7 days per request, every revision). Their full text is
then fetched in batches of 200 message IDs (`/remit?messageId=...`) into
`raw/REMIT/ids_<first>_<last>.parquet`. A revision whose event lies outside the window is missing
from that listing, so a second pass asks `/remit/revisions?mrid=...` for every revision of every
`mrid` held, and fetches the revisions not yet held. A re-run reads the `id` column of the existing
files and fetches only the missing IDs.

**Open-Meteo.** The population-weighted mean temperature of eleven GB regions (Scotland has two
points) is built from Open-Meteo's ERA5 archive (outturn) and its Previous Runs API
(`temperature_2m_previous_day1` and `temperature_2m_previous_day2`, the forecasts issued one and
two days earlier). The weights are approximate regional populations written in `CITIES`. A chunk
that Open-Meteo cannot yet have completed, or whose last day has a missing hour, is not cached.
A daily quota refusal stops the script, to be resumed later.

Every timestamp is UTC. Column names are the API's names converted to snake case.
"""

import argparse
import json
import re
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final, NamedTuple

import httpx
import polars as pl
from studies.sources import STUDIES_DATA_DIR

ELEXON_API: Final[str] = "https://data.elexon.co.uk/bmrs/api/v1"
ARCHIVE_API: Final[str] = "https://archive-api.open-meteo.com/v1/archive"
PREVIOUS_RUNS_API: Final[str] = "https://previous-runs-api.open-meteo.com/v1/forecast"
ELEXON_ATTRIBUTION: Final[str] = (
    "Contains BMRS data © Elexon Limited copyright and database right 2026"
)

RAW_DIR: Final[Path] = STUDIES_DATA_DIR / "neso_dec_2026_alerts" / "raw"
TEMPERATURE_DIR_NAME: Final[str] = "temperature"
MEASURE_DIR_NAME: Final[str] = "_measure"
"""Where `--measure` writes its sample chunks, apart from the data folders."""

WINTER_WINDOWS: Final[tuple[tuple[date, date], ...]] = (
    (date(2023, 11, 1), date(2024, 2, 29)),
    (date(2024, 11, 1), date(2025, 2, 28)),
    (date(2025, 11, 1), date(2026, 2, 28)),
    (date(2026, 11, 1), date(2026, 12, 12)),
)
"""The days the study compares, inclusive, from November to the end of February."""

TEMPERATURE_WINDOWS: Final[tuple[tuple[date, date], ...]] = (
    *WINTER_WINDOWS[:3],
    (date(2026, 11, 1), date(2026, 12, 4)),
    (date(2026, 12, 5), date(2026, 12, 8)),
    (date(2026, 12, 9), date(2026, 12, 12)),
)
"""The temperature windows. The 2026 window is split so that the days before 5 December, which
Open-Meteo has completed, are cached on their own."""

NOTICE_WINDOWS: Final[tuple[tuple[date, date], ...]] = WINTER_WINDOWS
"""The windows of the system warnings, inclusive: every winter, so that the days of any earlier
notice can be left out of the comparison days."""

DEFAULT_LEAD_DAYS: Final[int] = 3
"""Forecasts published up to three days before a day are fetched, for `FOU2T14D` (published
from D-2) and the cutoffs on D-1."""
REMIT_WINDOW: Final[tuple[date, date]] = (date(2026, 11, 1), date(2026, 12, 12))
"""The event-time window of the REMIT messages, inclusive."""
REMIT_SPAN_DAYS: Final[int] = 7
"""The longest event-time range the REMIT list endpoint accepts, inclusive."""
REMIT_BATCH_SIZE: Final[int] = 200
REMIT_DIR_NAME: Final[str] = "REMIT"
TRAIL_DAYS: Final[int] = 1

RECENT_LAG: Final[timedelta] = timedelta(hours=24)
"""A chunk ending later than now minus this lag is skipped for the Elexon sources."""
ERA5_LAG: Final[timedelta] = timedelta(days=5)
"""Open-Meteo's ERA5 archive trails real time by about 5 days."""
PREVIOUS_RUNS_LAG: Final[timedelta] = timedelta(days=1)
LAST_DAY_HOURS: Final[int] = 24

FETCH_THREADS: Final[int] = 3
PAUSE_SECONDS: Final[float] = 0.3
HTTP_TIMEOUT_SECONDS: Final[float] = 300.0
HTTP_RETRIES: Final[int] = 6
BACKOFF_BASE_SECONDS: Final[float] = 5.0
TOO_MANY_REQUESTS: Final[int] = 429
FIRST_SERVER_ERROR: Final[int] = 500
OPEN_METEO_PAUSE_SECONDS: Final[float] = 1.0
CHUNK_TIME_FORMAT: Final[str] = "%Y-%m-%dT%H:%M:%SZ"
CHUNK_KEY_FORMAT: Final[str] = "%Y%m%dT%H%M"


@dataclass(frozen=True)
class Source:
    """One Elexon endpoint and how to cut a window of days into requests.

    Attributes:
        name: The folder name under `raw/`, and the name `--only` accepts.
        path: The endpoint path below `ELEXON_API`.
        by_settlement_date: Whether the endpoint is queried with `settlementDateFrom` and
            `settlementDateTo` instead of `publishDateTimeFrom` and `publishDateTimeTo`.
        span_hours: The length of one request. The API rejects a longer range for some endpoints.
        windows: The days the source covers, inclusive.
        lead_days: How many days before each window start the request range starts.
        trail_days: How many days after each window end the request range ends.
        extra_params: Query parameters sent with every request.
    """

    name: str
    path: str
    by_settlement_date: bool = False
    span_hours: int = 24
    windows: tuple[tuple[date, date], ...] = WINTER_WINDOWS
    lead_days: int = DEFAULT_LEAD_DAYS
    trail_days: int = TRAIL_DAYS
    extra_params: tuple[tuple[str, str], ...] = ()


MAY_BE_EMPTY: Final[frozenset[str]] = frozenset({"SYSWARN"})
"""Sources whose past chunks can legitimately hold no rows, because no warning was issued."""

SOURCES: Final[tuple[Source, ...]] = (
    Source(
        name="SYSWARN",
        path="/datasets/SYSWARN",
        windows=NOTICE_WINDOWS,
        lead_days=0,
        trail_days=0,
    ),
    Source(name="NDF", path="/datasets/NDF"),
    Source(name="TSDF", path="/datasets/TSDF", extra_params=(("boundary", "N"),)),
    Source(name="INDO", path="/datasets/INDO"),
    Source(name="ITSDO", path="/datasets/ITSDO"),
    Source(name="WINDFOR", path="/datasets/WINDFOR"),
    Source(name="FUELHH", path="/datasets/FUELHH", by_settlement_date=True, span_hours=7 * 24),
    Source(name="AGWS", path="/datasets/AGWS", span_hours=7 * 24),
    Source(
        name="interconnectors",
        path="/generation/outturn/interconnectors",
        by_settlement_date=True,
        span_hours=7 * 24,
    ),
    Source(name="MELNGC", path="/datasets/MELNGC", extra_params=(("boundary", "N"),)),
    Source(name="LOLPDRM", path="/datasets/LOLPDRM", span_hours=12),
    Source(name="FOU2T14D", path="/datasets/FOU2T14D"),
    Source(name="OCNMFD", path="/datasets/OCNMFD", span_hours=7 * 24),
)

TIMESTAMP_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "publish_time",
        "start_time",
        "created_time",
        "event_start_time",
        "event_end_time",
        "publishing_period_commencing_time",
    }
)
DATE_COLUMNS: Final[frozenset[str]] = frozenset({"settlement_date", "forecast_date"})
INTEGER_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "settlement_period",
        "demand",
        "margin",
        "generation",
        "output_usable",
        "surplus",
        "document_revision_number",
        "revision_number",
    }
)
FLOAT_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "quantity",
        "normal_capacity",
        "available_capacity",
        "unavailable_capacity",
        "loss_of_load_probability",
        "derated_margin",
    }
)


class City(NamedTuple):
    """A named GB point used for the temperature average."""

    name: str
    latitude: float
    longitude: float
    population_millions: float


CITIES: Final[tuple[City, ...]] = (
    City(name="North East", latitude=54.98, longitude=-1.62, population_millions=2.68),
    City(name="North West", latitude=53.48, longitude=-2.24, population_millions=7.52),
    City(
        name="Yorkshire and the Humber", latitude=53.80, longitude=-1.55, population_millions=5.54
    ),
    City(name="East Midlands", latitude=52.95, longitude=-1.15, population_millions=4.93),
    City(name="West Midlands", latitude=52.48, longitude=-1.90, population_millions=6.02),
    City(name="East of England", latitude=52.21, longitude=0.12, population_millions=6.40),
    City(name="London", latitude=51.51, longitude=-0.13, population_millions=8.87),
    City(name="South East", latitude=51.45, longitude=-0.97, population_millions=9.38),
    City(name="South West", latitude=51.45, longitude=-2.59, population_millions=5.77),
    City(name="Wales", latitude=51.48, longitude=-3.18, population_millions=3.13),
    City(name="Scotland Glasgow", latitude=55.86, longitude=-4.25, population_millions=2.90),
    City(name="Scotland Edinburgh", latitude=55.95, longitude=-3.19, population_millions=2.55),
)
"""Eleven GB regions, each represented by one city, with Scotland split between Glasgow and
Edinburgh. The weights are approximate mid-2022 population estimates of each region in millions
(approximate; check against ONS before publication). They weight a temperature index and do not
claim demographic accuracy."""

TEMPERATURE_PRODUCTS: Final[tuple[tuple[str, str, str, timedelta], ...]] = (
    ("era5", ARCHIVE_API, "temperature_2m", ERA5_LAG),
    ("previous_day1", PREVIOUS_RUNS_API, "temperature_2m_previous_day1", PREVIOUS_RUNS_LAG),
    ("previous_day2", PREVIOUS_RUNS_API, "temperature_2m_previous_day2", PREVIOUS_RUNS_LAG),
)
"""Per product: the folder name, the API URL, the hourly variable, and the caching lag."""


class Chunk(NamedTuple):
    """One request: its cache key, its query parameters, and the end of the range it asks for."""

    key: str
    params: dict[str, str]
    ends_at: datetime


class FetchedChunk(NamedTuple):
    """The decoded rows of one request and the size of the response body."""

    rows: list[dict]
    body_bytes: int


def utc_midnight(*, day: date) -> datetime:
    """Return 00:00 UTC on `day`."""
    return datetime(year=day.year, month=day.month, day=day.day, tzinfo=UTC)


def source_chunks(*, source: Source) -> list[Chunk]:
    """Cut a source's windows into requests no longer than the source's span.

    Args:
        source: The endpoint and its windows.

    Returns:
        The requests, in time order. A publish-time request spans `span_hours` from its start to
        one second before the next request starts, because the API's range is inclusive.
    """
    chunks: list[Chunk] = []
    span = timedelta(hours=source.span_hours)
    for window_start, window_end in source.windows:
        cursor = utc_midnight(day=window_start - timedelta(days=source.lead_days))
        stop = utc_midnight(day=window_end + timedelta(days=source.trail_days + 1))
        while cursor < stop:
            chunk_end = min(cursor + span, stop)
            if source.by_settlement_date:
                last_day = (chunk_end - timedelta(seconds=1)).date()
                params = {
                    "settlementDateFrom": cursor.date().isoformat(),
                    "settlementDateTo": last_day.isoformat(),
                }
                key = f"{cursor.date()}_{last_day}"
            else:
                last_second = chunk_end - timedelta(seconds=1)
                params = {
                    "publishDateTimeFrom": f"{cursor:{CHUNK_TIME_FORMAT}}",
                    "publishDateTimeTo": f"{last_second:{CHUNK_TIME_FORMAT}}",
                }
                key = f"{cursor:{CHUNK_KEY_FORMAT}}_{chunk_end:{CHUNK_KEY_FORMAT}}"
            chunks.append(
                Chunk(key=key, params={**params, **dict(source.extra_params)}, ends_at=chunk_end)
            )
            cursor = chunk_end
    return chunks


def get_with_retries(*, url: str, params: Mapping[str, str | list[str]]) -> httpx.Response:
    """GET `url`, retrying HTTP 429, 5xx, and network errors with exponential backoff.

    Args:
        url: The endpoint.
        params: Query parameters. A list value is sent as repeated keys.

    Returns:
        The successful response.

    Raises:
        httpx.HTTPStatusError: If the status is another 4xx, or every attempt fails.
    """
    last_error: Exception | None = None
    for attempt in range(HTTP_RETRIES):
        try:
            response = httpx.get(url, params=params, timeout=HTTP_TIMEOUT_SECONDS)
        except httpx.TransportError as error:
            last_error = error
        else:
            if response.status_code != TOO_MANY_REQUESTS and (
                response.status_code < FIRST_SERVER_ERROR
            ):
                if response.is_error:
                    raise httpx.HTTPStatusError(
                        f"{response.status_code} for {url} {params}: {response.text[:500]}",
                        request=response.request,
                        response=response,
                    )
                return response
            last_error = httpx.HTTPStatusError(
                f"{response.status_code} for {url} {params}",
                request=response.request,
                response=response,
            )
        if attempt < HTTP_RETRIES - 1:
            time.sleep(BACKOFF_BASE_SECONDS * 2**attempt)
    raise RuntimeError(f"{url} {params} failed {HTTP_RETRIES} times") from last_error


def fetch_rows(*, source: Source, chunk: Chunk) -> FetchedChunk:
    """Request one chunk and return the rows of its `data` list.

    Args:
        source: The endpoint.
        chunk: The request.

    Returns:
        The rows and the size of the response body.

    Raises:
        TypeError: If the response has no `data` list.
    """
    response = get_with_retries(url=f"{ELEXON_API}{source.path}", params=chunk.params)
    time.sleep(PAUSE_SECONDS)
    body = response.json()
    if not isinstance(body, dict) or not isinstance(body.get("data"), list):
        raise TypeError(f"{source.name} {chunk.key}: no `data` list in the response")
    return FetchedChunk(rows=body["data"], body_bytes=len(response.content))


def to_snake_case(*, name: str) -> str:
    """Convert an API field name such as `affectedUnitEIC` to `affected_unit_eic`."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()


def rows_to_frame(*, rows: Sequence[dict]) -> pl.DataFrame:
    """Build a typed frame from the API's rows.

    Args:
        rows: The rows of one response. A nested list or dictionary is stored as a JSON string.

    Returns:
        A frame with snake-case columns. Timestamp columns are UTC datetimes, date columns are
        dates, and a column the chunk holds only nulls in is a string, so that chunks combine.
    """
    prepared = [
        {
            to_snake_case(name=name): json.dumps(value) if isinstance(value, list | dict) else value
            for name, value in row.items()
        }
        for row in rows
    ]
    frame = pl.DataFrame(prepared, infer_schema_length=None)
    conversions: dict[str, pl.Expr] = {}
    for name in frame.columns:
        text = pl.col(name).cast(pl.String)
        if name in TIMESTAMP_COLUMNS:
            conversions[name] = text.str.to_datetime(time_zone="UTC", time_unit="us")
        elif name in DATE_COLUMNS:
            conversions[name] = text.str.to_date()
        elif name in INTEGER_COLUMNS:
            conversions[name] = pl.col(name).cast(pl.Int64)
        elif name in FLOAT_COLUMNS:
            conversions[name] = pl.col(name).cast(pl.Float64)
        elif frame.schema[name] == pl.Null:
            conversions[name] = text
    return frame.with_columns(**conversions)


def write_parquet_atomically(*, frame: pl.DataFrame, path: Path) -> None:
    """Write `frame` to `path` through a `.partial` file, so a killed run leaves no truncation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".parquet.partial")
    frame.write_parquet(partial)
    partial.rename(path)


def fetch_source_chunk(*, source: Source, chunk: Chunk, now: datetime) -> str:
    """Fetch and cache one chunk unless it is cached already or too recent.

    Args:
        source: The endpoint.
        chunk: The request.
        now: The current time.

    Returns:
        A one-line status for the log.
    """
    path = RAW_DIR / source.name / f"{chunk.key}.parquet"
    if path.exists():
        return f"{source.name} {chunk.key}: cached"
    if chunk.ends_at > now - RECENT_LAG:
        return f"{source.name} {chunk.key}: ends within {RECENT_LAG} of now, not fetched"
    fetched = fetch_rows(source=source, chunk=chunk)
    frame = rows_to_frame(rows=fetched.rows)
    if frame.is_empty() and chunk.ends_at <= now and source.name not in MAY_BE_EMPTY:
        raise RuntimeError(
            f"{source.name} {chunk.key}: empty response for a past chunk, not cached"
        )
    write_parquet_atomically(frame=frame, path=path)
    note = "  EMPTY" if frame.is_empty() else ""
    return f"{source.name} {chunk.key}: {frame.height} rows, {fetched.body_bytes} bytes{note}"


def fetch_source(*, source: Source, now: datetime) -> list[str]:
    """Fetch every chunk of a source on a thread pool.

    Args:
        source: The endpoint.
        now: The current time.

    Returns:
        The descriptions of the chunks that failed. Each failure is logged and the other chunks
        carry on, so one bad chunk does not stop the run.
    """
    (RAW_DIR / source.name).mkdir(parents=True, exist_ok=True)
    chunks = source_chunks(source=source)
    print(f"{source.name}: {len(chunks)} chunks", flush=True)
    failures: list[str] = []

    def run(chunk: Chunk) -> None:
        try:
            print(fetch_source_chunk(source=source, chunk=chunk, now=now), flush=True)
        except Exception as error:  # noqa: BLE001 - log any failure, finish the other chunks
            message = f"{source.name} {chunk.key}: FAILED {error!r}"
            print(message, flush=True)
            failures.append(message)

    with ThreadPoolExecutor(max_workers=FETCH_THREADS) as pool:
        list(pool.map(run, chunks))
    return failures


def measure_source(*, source: Source) -> None:
    """Fetch the middle chunk of a source and extrapolate the whole download.

    Args:
        source: The endpoint.
    """
    chunks = source_chunks(source=source)
    chunk = chunks[len(chunks) // 2]
    fetched = fetch_rows(source=source, chunk=chunk)
    frame = rows_to_frame(rows=fetched.rows)
    path = RAW_DIR / MEASURE_DIR_NAME / f"{source.name}_{chunk.key}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet_atomically(frame=frame, path=path)
    parquet_bytes = path.stat().st_size
    print(
        f"{source.name}: chunk {chunk.key} {frame.height} rows, "
        f"JSON {fetched.body_bytes / 1e6:.2f} MB, "
        f"parquet {parquet_bytes / 1e6:.3f} MB; {len(chunks)} chunks would be about "
        f"{len(chunks) * fetched.body_bytes / 1e9:.2f} GB of JSON and "
        f"{len(chunks) * parquet_bytes / 1e9:.3f} GB of parquet",
        flush=True,
    )


def remit_event_ranges() -> list[tuple[datetime, datetime]]:
    """Cut `REMIT_WINDOW` into event-time ranges the list endpoint accepts.

    Returns:
        The first and last second of each range. The endpoint's range is inclusive and must not
        exceed 7 days, so each range ends one second before the next one starts.
    """
    ranges: list[tuple[datetime, datetime]] = []
    cursor = utc_midnight(day=REMIT_WINDOW[0])
    stop = utc_midnight(day=REMIT_WINDOW[1] + timedelta(days=1))
    while cursor < stop:
        range_end = min(cursor + timedelta(days=REMIT_SPAN_DAYS), stop)
        ranges.append((cursor, range_end - timedelta(seconds=1)))
        cursor = range_end
    return ranges


def list_remit_ids() -> list[int]:
    """List the ID of every REMIT revision whose event overlaps `REMIT_WINDOW`."""
    ids: set[int] = set()
    for first, last in remit_event_ranges():
        response = get_with_retries(
            url=f"{ELEXON_API}/remit/list/by-event",
            params={
                "from": f"{first:{CHUNK_TIME_FORMAT}}",
                "to": f"{last:{CHUNK_TIME_FORMAT}}",
                "latestRevisionOnly": "false",
            },
        )
        time.sleep(PAUSE_SECONDS)
        listed = {message["id"] for message in response.json()["data"]}
        print(f"REMIT list {first:{CHUNK_TIME_FORMAT}}: {len(listed)} revisions", flush=True)
        ids |= listed
    return sorted(ids)


def cached_remit_ids() -> set[int]:
    """Return the message IDs already held in `raw/REMIT/ids_*.parquet`."""
    paths = sorted((RAW_DIR / REMIT_DIR_NAME).glob("ids_*.parquet"))
    cached: set[int] = set()
    for path in paths:
        frame = pl.read_parquet(path)
        if "id" in frame.columns:
            cached |= set(frame["id"].to_list())
    return cached


def fetch_remit_batch(*, batch: list[int]) -> str:
    """Fetch the full text of one batch of REMIT messages and cache it.

    Args:
        batch: The message IDs, in ascending order.

    Returns:
        A one-line status for the log.

    Raises:
        TypeError: If the response has no `data` list.
    """
    response = get_with_retries(
        url=f"{ELEXON_API}/remit", params={"messageId": [str(message) for message in batch]}
    )
    time.sleep(PAUSE_SECONDS)
    body = response.json()
    if not isinstance(body, dict) or not isinstance(body.get("data"), list):
        raise TypeError(f"REMIT {batch[0]}_{batch[-1]}: no `data` list in the response")
    frame = rows_to_frame(rows=body["data"])
    path = RAW_DIR / REMIT_DIR_NAME / f"ids_{batch[0]}_{batch[-1]}.parquet"
    if path.exists():
        stamp = f"{datetime.now(tz=UTC):%Y%m%dT%H%M%S}"
        path = path.with_name(f"ids_{batch[0]}_{batch[-1]}_{stamp}.parquet")
    write_parquet_atomically(frame=frame, path=path)
    return (
        f"REMIT ids {batch[0]} to {batch[-1]}: asked {len(batch)}, got {frame.height} rows, "
        f"{len(response.content)} bytes"
    )


def cached_remit_mrids() -> list[str]:
    """Return the distinct `mrid` values held in `raw/REMIT/ids_*.parquet`."""
    paths = sorted((RAW_DIR / REMIT_DIR_NAME).glob("ids_*.parquet"))
    mrids: set[str] = set()
    for path in paths:
        frame = pl.read_parquet(path)
        if "mrid" in frame.columns:
            mrids |= set(frame["mrid"].drop_nulls().to_list())
    return sorted(mrids)


def list_remit_revision_ids() -> list[int]:
    """List the ID of every revision of every message whose `mrid` is already cached.

    A revision whose event lies outside `REMIT_WINDOW` is missing from the by-event listing, so
    `/remit/revisions?mrid=...` asks for all the revisions of each held `mrid`. An `mrid` that
    unrelated assets share returns the revisions of all those assets.
    """
    mrids = cached_remit_mrids()
    ids: set[int] = set()

    def run(mrid: str) -> set[int]:
        response = get_with_retries(url=f"{ELEXON_API}/remit/revisions", params={"mrid": mrid})
        time.sleep(PAUSE_SECONDS)
        return {message["id"] for message in response.json()["data"]}

    with ThreadPoolExecutor(max_workers=FETCH_THREADS) as pool:
        for listed in pool.map(run, mrids):
            ids |= listed
    print(f"REMIT revisions: {len(ids)} IDs for {len(mrids)} mrids", flush=True)
    return sorted(ids)


def fetch_remit() -> list[str]:
    """Fetch every REMIT revision by event time, then every other revision of those messages.

    The IDs already cached are skipped.

    Returns:
        The descriptions of the failed batches.
    """
    (RAW_DIR / REMIT_DIR_NAME).mkdir(parents=True, exist_ok=True)
    missing = sorted(set(list_remit_ids()) - cached_remit_ids())
    failures = fetch_remit_batches(missing=missing)
    missing = sorted(set(list_remit_revision_ids()) - cached_remit_ids())
    return failures + fetch_remit_batches(missing=missing)


def fetch_remit_batches(*, missing: list[int]) -> list[str]:
    """Fetch the full text of the REMIT messages `missing`, in batches.

    Args:
        missing: The identifiers of the REMIT messages to fetch.

    Returns:
        The descriptions of the failed batches.
    """
    batches = [
        missing[start : start + REMIT_BATCH_SIZE]
        for start in range(0, len(missing), REMIT_BATCH_SIZE)
    ]
    print(f"REMIT: {len(missing)} missing messages in {len(batches)} batches", flush=True)
    failures: list[str] = []

    def run(batch: list[int]) -> None:
        try:
            print(fetch_remit_batch(batch=batch), flush=True)
        except Exception as error:  # noqa: BLE001 - log any failure, finish the other batches
            message = f"REMIT ids {batch[0]}_{batch[-1]}: FAILED {error!r}"
            print(message, flush=True)
            failures.append(message)

    with ThreadPoolExecutor(max_workers=FETCH_THREADS) as pool:
        list(pool.map(run, batches))
    return failures


def city_chunk_path(*, product: str, city: City, window: tuple[date, date]) -> Path:
    """Return the cache file of one city, product, and window."""
    return (
        RAW_DIR
        / TEMPERATURE_DIR_NAME
        / "_city_cache"
        / product
        / f"{city.name}_{window[0].isoformat()}_{window[1].isoformat()}.parquet"
    )


def fetch_city_chunk(
    *, product: str, url: str, variable: str, lag: timedelta, city: City, window: tuple[date, date]
) -> str:
    """Fetch the hourly temperature of one city over one window and cache it.

    Args:
        product: The folder name of the product.
        url: The Open-Meteo API URL.
        variable: The hourly variable name.
        lag: A window ending later than now minus this lag is skipped, because Open-Meteo has
            not completed it yet.
        city: The city.
        window: The first and last day.

    Returns:
        A one-line status for the log.

    Raises:
        RuntimeError: If Open-Meteo refuses for its daily quota, so the run stops until a later day.
    """
    path = city_chunk_path(product=product, city=city, window=window)
    if path.exists():
        return f"temperature {product} {city.name} {window[0]}: cached"
    now = datetime.now(tz=UTC)
    if utc_midnight(day=window[1] + timedelta(days=1)) > now - lag:
        return f"temperature {product} {city.name} {window[0]}: too recent, not cached"
    response = httpx.get(
        url,
        params={
            "latitude": city.latitude,
            "longitude": city.longitude,
            "start_date": window[0].isoformat(),
            "end_date": window[1].isoformat(),
            "hourly": variable,
            "timezone": "UTC",
            **({"models": "era5"} if product == "era5" else {}),
        },
        timeout=HTTP_TIMEOUT_SECONDS,
    )
    time.sleep(OPEN_METEO_PAUSE_SECONDS)
    if "limit exceeded" in response.text:
        raise RuntimeError(f"Open-Meteo quota refusal: {response.text[:300]}. Resume later.")
    response.raise_for_status()
    body = response.json()
    frame = pl.DataFrame(
        {
            "time": body["hourly"]["time"],
            "temperature_c": body["hourly"][variable],
        },
        schema={"time": pl.String, "temperature_c": pl.Float64},
    ).with_columns(
        time=pl.col("time").str.to_datetime(format="%Y-%m-%dT%H:%M", time_zone="UTC"),
        city=pl.lit(city.name),
        grid_latitude=pl.lit(body["latitude"]),
        grid_longitude=pl.lit(body["longitude"]),
    )
    nulls = frame["temperature_c"].null_count()
    last_day_nulls = frame["temperature_c"].tail(LAST_DAY_HOURS).null_count()
    if last_day_nulls > 0:
        return (
            f"temperature {product} {city.name} {window[0]}: last day incomplete "
            f"({last_day_nulls} null hours), not cached"
        )
    write_parquet_atomically(frame=frame, path=path)
    return f"temperature {product} {city.name} {window[0]}: {frame.height} hours, {nulls} nulls"


def daily_gb_mean(*, product: str, windows: Sequence[tuple[date, date]]) -> pl.DataFrame:
    """Average the cached hourly city temperatures to a population-weighted daily GB mean.

    Args:
        product: The folder name of the product.
        windows: The windows requested in this run.

    Returns:
        One row per UTC day for which every city has all 24 hours, with the column
        `<product>_mean_c`.
    """
    paths = [
        path
        for city in CITIES
        for window in windows
        if (path := city_chunk_path(product=product, city=city, window=window)).exists()
    ]
    weights = pl.DataFrame(
        {"city": [c.name for c in CITIES], "weight": [c.population_millions for c in CITIES]}
    )
    if not paths:
        return pl.DataFrame(schema={"date": pl.Date, f"{product}_mean_c": pl.Float64})
    return (
        pl.concat([pl.read_parquet(path) for path in paths])
        .group_by(pl.col("time").dt.date().alias("date"), "city")
        .agg(mean_c=pl.col("temperature_c").mean(), hours=pl.col("temperature_c").count())
        .filter(pl.col("hours") == 24)
        .join(weights, on="city", how="inner")
        .group_by("date")
        .agg(
            n_cities=pl.len(),
            weighted_sum=(pl.col("mean_c") * pl.col("weight")).sum(),
            weight_sum=pl.col("weight").sum(),
        )
        .filter(pl.col("n_cities") == len(CITIES))
        .select("date", **{f"{product}_mean_c": pl.col("weighted_sum") / pl.col("weight_sum")})
        .sort("date")
    )


def fetch_temperature(*, windows: Sequence[tuple[date, date]]) -> list[str]:
    """Fetch the city temperatures sequentially and write the daily GB mean.

    Args:
        windows: The windows to fetch.

    Returns:
        The descriptions of the failed chunks.
    """
    (RAW_DIR / TEMPERATURE_DIR_NAME).mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    daily: pl.DataFrame | None = None
    for product, url, variable, lag in TEMPERATURE_PRODUCTS:
        for city in CITIES:
            for window in windows:
                try:
                    print(
                        fetch_city_chunk(
                            product=product,
                            url=url,
                            variable=variable,
                            lag=lag,
                            city=city,
                            window=window,
                        ),
                        flush=True,
                    )
                except RuntimeError:
                    raise
                except Exception as error:  # noqa: BLE001 - log, carry on with other chunks
                    message = f"temperature {product} {city.name} {window[0]}: FAILED {error!r}"
                    print(message, flush=True)
                    failures.append(message)
        product_daily = daily_gb_mean(product=product, windows=windows)
        daily = (
            product_daily
            if daily is None
            else daily.join(product_daily, on="date", how="full", coalesce=True)
        )
    if daily is not None:
        write_parquet_atomically(
            frame=daily.sort("date"),
            path=RAW_DIR / TEMPERATURE_DIR_NAME / "gb_daily_temperature.parquet",
        )
        lineage = {
            "retrieved_at_utc": f"{datetime.now(tz=UTC):%Y-%m-%dT%H:%M:%SZ}",
            "sources": {product: url for product, url, _, _ in TEMPERATURE_PRODUCTS},
            "variables": {product: variable for product, _, variable, _ in TEMPERATURE_PRODUCTS},
            "windows": [[start.isoformat(), end.isoformat()] for start, end in windows],
            "cities": [city._asdict() for city in CITIES],
            "weights_note": "approximate; check against ONS before publication",
            "daily_mean_rule": "UTC day; a city needs all 24 hours; a day needs all cities",
        }
        (RAW_DIR / TEMPERATURE_DIR_NAME / "lineage.json").write_text(json.dumps(lineage, indent=2))
        print(f"temperature: {daily.height} days in gb_daily_temperature.parquet", flush=True)
    return failures


def main() -> int:
    """Run the download.

    Returns:
        The process exit code: 0 if every chunk succeeded, 1 otherwise.
    """
    names = [source.name for source in SOURCES] + [REMIT_DIR_NAME, TEMPERATURE_DIR_NAME]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="+", choices=names, default=names)
    parser.add_argument("--measure", action="store_true", help="fetch one chunk of each source")
    arguments = parser.parse_args()
    now = datetime.now(tz=UTC)
    selected = [source for source in SOURCES if source.name in arguments.only]
    if arguments.measure:
        for source in selected:
            measure_source(source=source)
        return 0
    failures: list[str] = []
    for source in selected:
        failures += fetch_source(source=source, now=now)
    if REMIT_DIR_NAME in arguments.only and not arguments.measure:
        failures += fetch_remit()
    if TEMPERATURE_DIR_NAME in arguments.only:
        failures += fetch_temperature(windows=TEMPERATURE_WINDOWS)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "ATTRIBUTION.txt").write_text(f"{ELEXON_ATTRIBUTION}\n")
    for failure in failures:
        print(failure)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
