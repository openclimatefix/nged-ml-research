"""Experiment 778: download the 2013 to 2023 history of French demand and station temperature.

Run: `PYTHONUNBUFFERED=1 PYTHONPATH=src:studies/weather_downloads uv run --no-sync python
ml-experiments/00778-national-demand-france-part-1-data-benchmarks-and-gam/e00778_fetch_backfill.py
--part all --france-study-dir <France study folder>`. Add `--smoke` to fetch one chunk of each part
into `.claude/scratch/e00778_fetch_smoke/` instead of the experiment's data folder.

Five parts, each run on request with
`--part entsoe|eco2mix-national|eco2mix-regional|stations|offsets|all`:

- `entsoe`: ENTSO-E's actual total load (documentType A65, processType A16) and RTE's day-ahead
  total load forecast (A65, A01) for the French bidding zone, one request per month, 2015 to 2022.
  The France study holds 2023 onwards. The token is read from `~/.config/entsoe/token` and is never
  printed, logged, or written: every ENTSO-E error is re-raised without the request URL.
- `eco2mix-national`: éCO2mix's consolidated national file (`eco2mix-national-cons-def`), 2015 to
  2023: consumption and RTE's day-ahead and same-day forecasts.
- `eco2mix-regional`: éCO2mix's consolidated regional file (`eco2mix-regional-cons-def`), 2013 to
  2023: consumption per région.
- `stations`: Météo-France's hourly station files (Licence Ouverte 2.0), the `2010-2019` and
  `previous-2020-2024` files of each département that holds one of the France study's 240
  temperature stations, cut to those stations and to 2015 to 2023.
- `offsets`: for each month of 2015 to 2022, the time shift of éCO2mix national consumption that
  best matches ENTSO-E's actual load, which exposes a time-stamp fault lasting a few months.

Every chunk is written atomically to its own file before the next request, and a rerun skips every
chunk already on disk. A chunk with no data raises instead of being cached. Each part ends by
combining its chunks, validating the result, and writing a README and a lineage note. With
`--part all`, a failed part is logged and the later parts still run; the script then exits
non-zero.
"""

import argparse
import gzip
import io
import json
import shutil
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final, Literal, TypedDict, get_args

import httpx
import polars as pl
from lineage import write_lineage_note, write_readme
from studies.experiment_store import ML_EXPERIMENTS_DATA_DIR

PartType = Literal["entsoe", "eco2mix-national", "eco2mix-regional", "stations", "offsets", "all"]


class PartNotes(TypedDict):
    """The README and lineage fields of one part."""

    name: str
    page: str
    source: str
    request: str
    variables: list[str]
    columns: dict[str, str]
    docs: dict[str, str]
    gotchas: list[str]


EXPERIMENT_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00778-national-demand-france-part-1-data-benchmarks-and-gam"
)
BACKFILL_DIR: Final[Path] = EXPERIMENT_DIR / "inputs" / "backfill"
SMOKE_DIR: Final[Path] = Path(__file__).resolve().parents[2] / ".claude/scratch/e00778_fetch_smoke"
"""Where `--smoke` writes, so a smoke run never touches the experiment's data folder."""
SCRIPT_PATH: Final[str] = (
    "ml-experiments/00778-national-demand-france-part-1-data-benchmarks-and-gam/"
    "e00778_fetch_backfill.py"
)

ENTSOE_URL: Final[str] = "https://web-api.tp.entsoe.eu/api"
ENTSOE_TOKEN_PATH: Final[Path] = Path.home() / ".config/entsoe/token"
ENTSOE_FRANCE: Final[str] = "10YFR-RTE------C"
ENTSOE_NS: Final[dict[str, str]] = {
    "gl": "urn:iec62325.351:tc57wg16:451-6:generationloaddocument:3:0"
}
ENTSOE_PROCESS_TYPES: Final[dict[str, str]] = {"actual": "A16", "day_ahead": "A01"}
"""ENTSO-E's processType codes: A16 realised (actual load), A01 day-ahead (RTE's forecast)."""
ENTSOE_FIRST: Final[date] = date(2015, 1, 1)
ENTSOE_LAST: Final[date] = date(2022, 12, 31)

ODRE_URL: Final[str] = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets"
ECO2MIX_NATIONAL_FIRST: Final[date] = date(2015, 1, 1)
ECO2MIX_REGIONAL_FIRST: Final[date] = date(2013, 1, 1)
ECO2MIX_LAST: Final[date] = date(2023, 12, 31)

MF_URL: Final[str] = (
    "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/H_{dept}_{kind}.csv.gz"
)
MF_FILE_KINDS: Final[tuple[str, ...]] = ("2010-2019", "previous-2020-2024")
STATION_FIRST: Final[datetime] = datetime(2015, 1, 1, tzinfo=UTC)
STATION_END: Final[datetime] = datetime(2024, 1, 1, tzinfo=UTC)
STATION_VALUE_COLUMNS: Final[tuple[str, ...]] = ("T", "U", "GLO", "INS", "VV")
GLO_J_PER_CM2_TO_W_PER_M2: Final[float] = 10_000.0 / 3_600.0
"""Global radiation in the files is J/cm² over the hour; times 10,000 / 3,600 gives the mean
W/m²."""
PLAUSIBLE_T_C: Final[tuple[float, float]] = (-35.0, 45.0)
PLAUSIBLE_LOAD_MW: Final[tuple[float, float]] = (20_000.0, 105_000.0)
"""Hourly French national load outside this range is counted as implausible."""
OFFSET_CANDIDATES_MIN: Final[tuple[int, ...]] = (-90, -60, -30, 0, 30, 60)
"""Shifts, in minutes, added to éCO2mix's labels before comparing with ENTSO-E's load."""
EXPECTED_ECO2MIX_OFFSET_MIN: Final[int] = -30
"""The France study's data problem 5: consolidated measured columns are labelled 30 minutes late."""

HTTP_TIMEOUT_S: Final[float] = 300.0
HTTP_RETRIES: Final[int] = 6


class SecretSafeError(RuntimeError):
    """An HTTP failure re-raised without the request URL, which can carry the ENTSO-E token."""


def _month_starts(*, first: date, last: date) -> list[date]:
    """Return the first day of every calendar month from `first`'s month to `last`'s."""
    months: list[date] = []
    cursor = first.replace(day=1)
    while cursor <= last:
        months.append(cursor)
        cursor = _next_month(month=cursor)
    return months


def _next_month(*, month: date) -> date:
    """Return the first day of the month after `month`."""
    return (month.replace(day=28) + timedelta(days=4)).replace(day=1)


def _utc(*, day: date) -> datetime:
    """Return midnight UTC at the start of `day`."""
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


def _write_parquet(*, frame: pl.DataFrame, path: Path) -> None:
    """Write `frame` to `path` through a `.partial` file, so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    frame.write_parquet(partial)
    partial.rename(path)


def _get(*, client: httpx.Client, url: str, params: dict[str, str], label: str) -> httpx.Response:
    """Send one GET, retrying with a growing pause on a 429, a 5xx, or a network error.

    Every failure is re-raised as `SecretSafeError` with `label` and the status only, never the
    request URL, because an ENTSO-E URL carries the token.

    Args:
        client: The HTTP client to send the request with.
        url: The URL to request.
        params: The query parameters.
        label: The chunk's name, for log lines and error messages.

    Returns:
        The successful response.

    Raises:
        SecretSafeError: On a 4xx status, which is never retried, or when every retry fails.
    """
    for attempt in range(HTTP_RETRIES):
        pause = 0
        try:
            response = client.get(url, params=params, timeout=HTTP_TIMEOUT_S)
        except httpx.TransportError as error:
            pause = 5 * (attempt + 1)
            print(f"{label}: {type(error).__name__}, retry in {pause} s", flush=True)
        else:
            if response.status_code in (429, 500, 502, 503, 504):
                pause = 20 * (attempt + 1)
                print(f"{label}: HTTP {response.status_code}, retry in {pause} s", flush=True)
            elif response.is_error:
                msg = f"{label}: HTTP {response.status_code}"
                raise SecretSafeError(msg) from None
            else:
                return response
        time.sleep(pause)
    msg = f"{label}: gave up after {HTTP_RETRIES} attempts"
    raise SecretSafeError(msg) from None


# ENTSO-E.


def parse_entsoe_load(*, xml_text: str, label: str) -> pl.DataFrame:
    """Parse an ENTSO-E A65 load document into one row per period start, in UTC.

    The French series uses curve type A03 (variable-sized blocks): a position missing from a
    period repeats the value of the position before it, so every period is expanded to all its
    positions and forward-filled, and the filled rows are flagged.

    Args:
        xml_text: The body of one ENTSO-E API response.
        label: The chunk's name, for error messages.

    Returns:
        A frame of `time` (UTC, period start), `load_mw`, `resolution_minutes`, and `filled`.

    Raises:
        ValueError: If ENTSO-E answered with an acknowledgement (no data), the document has no
            point, two periods share a start time, or a resolution is not 15, 30, or 60 minutes.
    """
    root = ET.fromstring(xml_text)
    if root.tag.endswith("Acknowledgement_MarketDocument"):
        reason = " ".join(t.text or "" for t in root.iter() if t.tag.endswith("text"))
        msg = f"{label}: ENTSO-E answered with no data: {reason.strip()}"
        raise ValueError(msg)
    rows: list[tuple[datetime, float | None, int, bool]] = []
    for period in root.iterfind(".//gl:TimeSeries/gl:Period", ENTSOE_NS):
        start_text = period.findtext("gl:timeInterval/gl:start", namespaces=ENTSOE_NS)
        end_text = period.findtext("gl:timeInterval/gl:end", namespaces=ENTSOE_NS)
        resolution = period.findtext("gl:resolution", namespaces=ENTSOE_NS)
        minutes = {"PT15M": 15, "PT30M": 30, "PT60M": 60}.get(resolution or "")
        if minutes is None or start_text is None or end_text is None:
            msg = f"{label}: unexpected period, resolution {resolution}, start {start_text}"
            raise ValueError(msg)
        start = datetime.strptime(start_text, "%Y-%m-%dT%H:%MZ").replace(tzinfo=UTC)
        end = datetime.strptime(end_text, "%Y-%m-%dT%H:%MZ").replace(tzinfo=UTC)
        n_positions = int((end - start) / timedelta(minutes=minutes))
        values: dict[int, float | None] = {}
        for point in period.iterfind("gl:Point", ENTSOE_NS):
            quantity = point.findtext("gl:quantity", namespaces=ENTSOE_NS)
            position = int(point.findtext("gl:position", namespaces=ENTSOE_NS) or "0")
            values[position] = float(quantity) if quantity else None
        last: float | None = None
        for position in range(1, n_positions + 1):
            filled = position not in values
            last = last if filled else values[position]
            rows.append(
                (start + timedelta(minutes=minutes * (position - 1)), last, minutes, filled)
            )
    frame = pl.DataFrame(
        rows,
        schema={
            "time": pl.Datetime("us", "UTC"),
            "load_mw": pl.Float64,
            "resolution_minutes": pl.Int32,
            "filled": pl.Boolean,
        },
        orient="row",
    )
    if frame.is_empty():
        msg = f"{label}: the document holds no point"
        raise ValueError(msg)
    if frame["time"].n_unique() != frame.height:
        msg = f"{label}: two periods share a start time"
        raise ValueError(msg)
    return frame


def fetch_entsoe_month(
    *, client: httpx.Client, token: str, kind: str, month: date, out_dir: Path
) -> Path:
    """Fetch one month of ENTSO-E load of `kind` (`actual` or `day_ahead`), unless on disk.

    Args:
        client: The HTTP client to send the request with.
        token: The ENTSO-E API security token.
        kind: The series to fetch, `actual` or `day_ahead`.
        month: The first day of the month to fetch.
        out_dir: The output folder, under which the month cache lives.

    Returns:
        The path of the month's parquet file.
    """
    path = out_dir / "entsoe" / "_month_cache" / kind / f"{month:%Y-%m}.parquet"
    if path.exists():
        return path
    end = _next_month(month=month)
    label = f"entsoe {kind} {month:%Y-%m}"
    response = _get(
        client=client,
        url=ENTSOE_URL,
        params={
            "securityToken": token,
            "documentType": "A65",
            "processType": ENTSOE_PROCESS_TYPES[kind],
            "outBiddingZone_Domain": ENTSOE_FRANCE,
            "periodStart": f"{month:%Y%m%d}0000",
            "periodEnd": f"{end:%Y%m%d}0000",
        },
        label=label,
    )
    frame = parse_entsoe_load(xml_text=response.text, label=label).filter(
        pl.col("time").is_between(_utc(day=month), _utc(day=end), closed="left")
    )
    _write_parquet(frame=frame, path=path)
    return path


def run_entsoe(*, client: httpx.Client, out_dir: Path, smoke: bool) -> dict[str, object]:
    """Fetch every month of both ENTSO-E series, then combine them onto a full hourly grid.

    Args:
        client: The HTTP client to send the requests with.
        out_dir: The output folder to write the month cache and the hourly file into.
        smoke: If true, fetch only the first month.

    Returns:
        The validation summary written into the lineage note.
    """
    token = ENTSOE_TOKEN_PATH.read_text().strip()
    months = _month_starts(first=ENTSOE_FIRST, last=ENTSOE_LAST)
    if smoke:
        months = months[:1]
    hourly_by_kind: list[pl.DataFrame] = []
    for kind in ENTSOE_PROCESS_TYPES:
        paths = []
        for month in months:
            paths.append(
                fetch_entsoe_month(
                    client=client, token=token, kind=kind, month=month, out_dir=out_dir
                )
            )
            print(f"entsoe {kind} {month:%Y-%m}: on disk", flush=True)
        raw = pl.read_parquet(paths).sort("time")
        if raw["time"].n_unique() != raw.height:
            msg = f"entsoe {kind}: duplicate times across months"
            raise ValueError(msg)
        hourly_by_kind.append(
            raw.group_by_dynamic(index_column="time", every="1h").agg(
                pl.col("load_mw").mean().alias(f"{kind}_mw"),
                pl.col("load_mw").count().alias(f"{kind}_values"),
                pl.col("filled").any().alias(f"{kind}_filled"),
                pl.col("resolution_minutes").max().alias(f"{kind}_resolution_minutes"),
            )
        )
    end = _next_month(month=months[-1])
    grid = pl.DataFrame(
        {
            "time": pl.datetime_range(
                _utc(day=months[0]), _utc(day=end), interval="1h", closed="left", eager=True
            ).dt.cast_time_unit("us")
        }
    )
    hourly = grid
    for frame in hourly_by_kind:
        hourly = hourly.join(frame, on="time", how="left")
    _write_parquet(frame=hourly, path=out_dir / "entsoe" / "entsoe_load_hourly.parquet")
    summary = validate_hourly_load(frame=hourly, columns=("actual_mw", "day_ahead_mw"))
    summary["filled_hours"] = {
        column: int(hourly[column].sum()) for column in ("actual_filled", "day_ahead_filled")
    }
    return summary


def validate_hourly_load(*, frame: pl.DataFrame, columns: tuple[str, ...]) -> dict[str, object]:
    """Count the hours, duplicates, nulls, and implausible values of an hourly load frame.

    Args:
        frame: The hourly load frame, with a `time` column.
        columns: The load columns, in MW, to check.

    Returns:
        A summary for the lineage note and the README.
    """
    low, high = PLAUSIBLE_LOAD_MW
    return {
        "rows": frame.height,
        "duplicate_times": frame.height - frame["time"].n_unique(),
        "first_time": str(frame["time"].min()),
        "last_time": str(frame["time"].max()),
        "null_counts": {column: frame[column].null_count() for column in columns},
        "nan_counts": {column: int(frame[column].is_nan().sum()) for column in columns},
        "implausible_counts": {
            column: frame.filter(~pl.col(column).is_between(low, high)).height for column in columns
        },
        "mean_peak_hour_utc_by_year": {
            column: frame.group_by(year=pl.col("time").dt.year(), hour=pl.col("time").dt.hour())
            .agg(pl.col(column).mean())
            .sort(column, descending=True, nulls_last=True)
            .group_by("year", maintain_order=True)
            .first()
            .sort("year")
            .select("year", "hour")
            .to_dicts()
            for column in columns
        },
    }


# éCO2mix.


def fetch_eco2mix_month(
    *, client: httpx.Client, dataset: str, level: str, month: date, out_dir: Path
) -> Path:
    """Fetch one month of an éCO2mix dataset with ODRÉ's CSV export, unless on disk.

    The `timezone=UTC` parameter makes ODRÉ return `date_heure` in UTC. The rows are stored in
    the order served, because the clock-change fix in `run_eco2mix` relies on that order.

    Args:
        client: The HTTP client to send the request with.
        dataset: The ODRÉ dataset identifier, such as `eco2mix-national-cons-def`.
        level: The éCO2mix level, `national` or `regional`.
        month: The first day of the month to fetch.
        out_dir: The output folder, under which the month cache lives.

    Returns:
        The path of the month's parquet file.

    Raises:
        ValueError: If the export holds no row.
    """
    path = out_dir / "eco2mix" / "_month_cache" / level / f"{month:%Y-%m}.parquet"
    if path.exists():
        return path
    end = _next_month(month=month)
    select = (
        "date_heure,consommation,prevision_j1,prevision_j"
        if level == "national"
        else "date_heure,code_insee_region,consommation"
    )
    response = _get(
        client=client,
        url=f"{ODRE_URL}/{dataset}/exports/csv",
        params={
            "where": (
                f"date_heure>=date'{month:%Y-%m-%d}T00:00:00Z' AND "
                f"date_heure<date'{end:%Y-%m-%d}T00:00:00Z'"
            ),
            "select": select,
            "order_by": "date_heure",
            "delimiter": ",",
            "timezone": "UTC",
        },
        label=f"eco2mix {level} {month:%Y-%m}",
    )
    frame = pl.read_csv(io.StringIO(response.text), infer_schema_length=0).with_row_index(
        "served_order"
    )
    if frame.is_empty():
        msg = f"{dataset} {month:%Y-%m}: the export holds no row"
        raise ValueError(msg)
    _write_parquet(frame=frame, path=path)
    return path


def run_eco2mix(
    *, client: httpx.Client, out_dir: Path, level: str, smoke: bool
) -> dict[str, object]:
    """Fetch every month of one éCO2mix level, then combine, repair the clock changes, and validate.

    On each spring clock change the files repeat the UTC hour 01:00 to 02:00, and the first copy
    holds the previous hour's values. The combine keeps the last copy in served order, which
    matches ENTSO-E's load, and counts the dropped rows. On each autumn clock change the files
    miss the UTC hour 00:00 to 01:00; those rows stay absent and are counted.

    Args:
        client: The HTTP client to send the requests with.
        out_dir: The output folder to write the month cache and the combined file into.
        level: The éCO2mix level, `national` or `regional`.
        smoke: If true, fetch only the first month.

    Returns:
        The validation summary written into the lineage note.
    """
    dataset = f"eco2mix-{level}-cons-def"
    first = ECO2MIX_NATIONAL_FIRST if level == "national" else ECO2MIX_REGIONAL_FIRST
    months = _month_starts(first=first, last=ECO2MIX_LAST)
    if smoke:
        months = months[:1]
    paths = []
    for month in months:
        paths.append(
            fetch_eco2mix_month(
                client=client, dataset=dataset, level=level, month=month, out_dir=out_dir
            )
        )
        print(f"eco2mix {level} {month:%Y-%m}: on disk", flush=True)
    keys = ["time"] if level == "national" else ["code_insee_region", "time"]
    raw = pl.concat(
        [
            pl.read_parquet(path).with_columns(month_rank=pl.lit(rank))
            for rank, path in enumerate(paths)
        ]
    )
    value_columns = [
        c for c in raw.columns if c not in ("date_heure", "code_insee_region", "served_order")
    ]
    value_columns = [c for c in value_columns if c != "month_rank"]
    typed = (
        raw.with_columns(
            time=pl.col("date_heure").str.to_datetime(time_zone="UTC", time_unit="us"),
            **{c: pl.col(c).cast(pl.Float64, strict=False) for c in value_columns},
        )
        .drop("date_heure")
        .sort("month_rank", "served_order")
    )
    frame = (
        typed.unique(subset=keys, keep="last", maintain_order=True)
        .drop("month_rank", "served_order")
        .sort(keys)
    )
    _write_parquet(frame=frame, path=out_dir / "eco2mix" / f"eco2mix_{level}_cons_def.parquet")
    step = pl.col("time").diff()
    steps = frame.with_columns(
        step_minutes=(
            step.over("code_insee_region") if level == "regional" else step
        ).dt.total_minutes()
    ).drop_nulls("step_minutes")
    summary: dict[str, object] = {
        "rows": frame.height,
        "clock_change_duplicate_rows_dropped": typed.height - frame.height,
        "duplicate_keys_after_repair": frame.height - frame.select(keys).n_unique(),
        "first_time": str(frame["time"].min()),
        "last_time": str(frame["time"].max()),
        "null_counts": {c: frame[c].null_count() for c in value_columns},
        "step_minutes_counts": steps.group_by("step_minutes").len().sort("step_minutes").to_dicts(),
    }
    if level == "regional":
        summary["regions_per_year"] = (
            frame.drop_nulls("consommation")
            .group_by(year=pl.col("time").dt.year())
            .agg(regions=pl.col("code_insee_region").n_unique())
            .sort("year")
            .to_dicts()
        )
    return summary


def run_offsets(*, out_dir: Path) -> dict[str, object]:
    """Find, per month, the shift of éCO2mix consumption labels that best matches ENTSO-E's load.

    Each candidate shift is added to éCO2mix's labels, the shifted half-hourly consumption is
    averaged to hours, and the mean absolute difference from ENTSO-E's hourly actual load is
    taken over the hours both have. A month whose best shift is not the expected -30 minutes is
    flagged.

    Args:
        out_dir: The output folder that holds the ENTSO-E and éCO2mix files, and receives the
            best-shift file.

    Returns:
        The per-month best shifts and the flagged months.
    """
    entsoe = pl.read_parquet(out_dir / "entsoe" / "entsoe_load_hourly.parquet").select(
        "time", "actual_mw"
    )
    eco2mix = (
        pl.read_parquet(out_dir / "eco2mix" / "eco2mix_national_cons_def.parquet")
        .select("time", "consommation")
        .drop_nulls("consommation")
    )
    results = []
    for shift in OFFSET_CANDIDATES_MIN:
        hourly = (
            eco2mix.with_columns(time=pl.col("time") + pl.duration(minutes=shift))
            .sort("time")
            .group_by_dynamic(index_column="time", every="1h")
            .agg(pl.col("consommation").mean())
        )
        results.append(
            hourly.join(entsoe, on="time", how="inner")
            .drop_nulls()
            .group_by(month=pl.col("time").dt.strftime("%Y-%m"))
            .agg(mae_mw=(pl.col("consommation") - pl.col("actual_mw")).abs().mean())
            .with_columns(shift_min=pl.lit(shift))
        )
    best = (
        pl.concat(results)
        .sort("month", "mae_mw")
        .group_by("month", maintain_order=True)
        .first()
        .sort("month")
    )
    _write_parquet(frame=best, path=out_dir / "offsets" / "eco2mix_vs_entsoe_best_shift.parquet")
    flagged = best.filter(pl.col("shift_min") != EXPECTED_ECO2MIX_OFFSET_MIN)
    return {
        "months": best.height,
        "best_shift_counts": best.group_by("shift_min").len().sort("shift_min").to_dicts(),
        "flagged_months": flagged.to_dicts(),
    }


# Météo-France stations.


def _filter_station_file(*, gz_path: Path, stations: list[str], kind: str) -> pl.DataFrame:
    """Decompress one station file to disk, and keep the selected stations' hours in 2015 to 2023.

    Every column is read as text and cast afterwards, because the files mix empty strings and
    numbers. The labels are UTC, so `time` is made timezone-aware.

    Args:
        gz_path: The gzipped station CSV file.
        stations: The `NUM_POSTE` identifiers of the stations to keep.
        kind: The file's period, one of `MF_FILE_KINDS`, stored as `file_kind`.

    Returns:
        One row per station and hour, with the station value columns as floats.
    """
    csv_path = gz_path.with_suffix("")
    with gzip.open(gz_path, "rb") as source, csv_path.open("wb") as target:
        shutil.copyfileobj(source, target, length=1 << 20)
    try:
        lazy = pl.scan_csv(csv_path, separator=";", infer_schema=False)
        present = [c for c in STATION_VALUE_COLUMNS if c in lazy.collect_schema().names()]
        frame = (
            lazy.filter(pl.col("NUM_POSTE").is_in(stations))
            .select("NUM_POSTE", "AAAAMMJJHH", *present)
            .collect()
        )
    finally:
        csv_path.unlink(missing_ok=True)
    return (
        frame.with_columns(
            time=(pl.col("AAAAMMJJHH") + "00")
            .str.to_datetime("%Y%m%d%H%M", time_unit="us")
            .dt.replace_time_zone("UTC"),
            file_kind=pl.lit(kind),
            **{
                c: pl.col(c).cast(pl.Float64, strict=False)
                if c in present
                else pl.lit(None, pl.Float64)
                for c in STATION_VALUE_COLUMNS
            },
        )
        .drop("AAAAMMJJHH")
        .filter(pl.col("time").is_between(STATION_FIRST, STATION_END, closed="left"))
    )


def _download(*, client: httpx.Client, url: str, path: Path) -> None:
    """Stream `url` to `path` through a `.partial` file.

    Args:
        client: The HTTP client to send the request with.
        url: The URL to download.
        path: The destination file.

    Raises:
        SecretSafeError: On a 4xx status, including a 404 for a file that does not exist, or when
            every retry fails.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    for attempt in range(HTTP_RETRIES):
        pause = 0
        try:
            with client.stream(
                "GET", url, timeout=HTTP_TIMEOUT_S, follow_redirects=True
            ) as response:
                if response.status_code in (429, 500, 502, 503, 504):
                    pause = 20 * (attempt + 1)
                    print(f"{path.name}: HTTP {response.status_code}, retry", flush=True)
                elif response.is_error:
                    msg = f"{path.name}: HTTP {response.status_code}"
                    raise SecretSafeError(msg) from None
                else:
                    with partial.open("wb") as handle:
                        for chunk in response.iter_bytes(chunk_size=1 << 20):
                            handle.write(chunk)
                    partial.rename(path)
                    return
        except httpx.TransportError as error:
            pause = 5 * (attempt + 1)
            print(f"{path.name}: {type(error).__name__}, retry", flush=True)
        time.sleep(pause)
    msg = f"{path.name}: gave up after {HTTP_RETRIES} attempts"
    raise SecretSafeError(msg)


def fetch_station_department(
    *, client: httpx.Client, out_dir: Path, dept: str, stations: list[str]
) -> Path:
    """Fetch both files of one département and write its selected stations' 2015 to 2023 hours.

    A (station, time) row in both files is taken from `previous-2020-2024`.

    Args:
        client: The HTTP client to send the requests with.
        out_dir: The output folder, under which the département cache lives.
        dept: The two-character département code.
        stations: The `NUM_POSTE` identifiers of the département's selected stations.

    Returns:
        The path of the département's parquet file.
    """
    path = out_dir / "stations" / "_dept_cache" / f"H_{dept}.parquet"
    if path.exists():
        return path
    work = out_dir / "stations" / "_raw"
    frames = []
    for kind in MF_FILE_KINDS:
        gz_path = work / f"H_{dept}_{kind}.csv.gz"
        _download(client=client, url=MF_URL.format(dept=dept, kind=kind), path=gz_path)
        frames.append(_filter_station_file(gz_path=gz_path, stations=stations, kind=kind))
        gz_path.unlink()
    frame = (
        pl.concat(frames)
        .with_columns(rank=(pl.col("file_kind") == "previous-2020-2024").cast(pl.Int8))
        .sort("NUM_POSTE", "time", "rank")
        .unique(subset=["NUM_POSTE", "time"], keep="last", maintain_order=True)
        .drop("rank", "file_kind")
    )
    _write_parquet(frame=frame, path=path)
    return path


def run_stations(
    *, client: httpx.Client, out_dir: Path, france_study_dir: Path, smoke: bool
) -> dict[str, object]:
    """Fetch every département's files, then combine, add the station weights, and validate.

    Args:
        client: The HTTP client to send the requests with.
        out_dir: The output folder to write the département cache and the combined file into.
        france_study_dir: The France study's folder, which holds
            `inputs/temperature_stations.parquet`.
        smoke: If true, fetch only the first département.

    Returns:
        The validation summary written into the lineage note.
    """
    station_list = pl.read_parquet(france_study_dir / "inputs" / "temperature_stations.parquet")
    by_dept = station_list.with_columns(dept=pl.col("NUM_POSTE").str.slice(0, 2))
    depts = sorted(by_dept["dept"].unique().to_list())
    if smoke:
        depts = depts[:1]
    paths = []
    for dept in depts:
        stations = by_dept.filter(pl.col("dept") == dept)["NUM_POSTE"].to_list()
        paths.append(
            fetch_station_department(client=client, out_dir=out_dir, dept=dept, stations=stations)
        )
        print(f"stations {dept}: on disk", flush=True)
    frame = (
        pl.read_parquet(paths)
        .rename({"NUM_POSTE": "station_id"})
        .join(
            station_list.select(pl.col("NUM_POSTE").alias("station_id"), "region", "weight"),
            on="station_id",
            how="inner",
        )
        .with_columns(GLO_w_m2=pl.col("GLO") * GLO_J_PER_CM2_TO_W_PER_M2)
        .drop("GLO")
        .sort("station_id", "time")
    )
    _write_parquet(frame=frame, path=out_dir / "stations" / "station_temperature_2015_2023.parquet")
    low, high = PLAUSIBLE_T_C
    per_year = (
        frame.drop_nulls("T")
        .group_by(year=pl.col("time").dt.year())
        .agg(stations=pl.col("station_id").n_unique())
        .sort("year")
    )
    return {
        "rows": frame.height,
        "stations_expected": by_dept.filter(pl.col("dept").is_in(depts)).height,
        "stations_with_rows": frame["station_id"].n_unique(),
        "duplicate_keys": frame.height - frame.select("station_id", "time").n_unique(),
        "first_time": str(frame["time"].min()),
        "last_time": str(frame["time"].max()),
        "null_counts": {c: frame[c].null_count() for c in ("T", "U", "GLO_w_m2", "INS", "VV")},
        "t_implausible": frame.filter(~pl.col("T").is_between(low, high)).height,
        "mean_t_peak_hour_utc": int(
            frame.group_by(hour=pl.col("time").dt.hour())
            .agg(pl.col("T").mean())
            .sort("T", descending=True)["hour"][0]
        ),
        "stations_with_temperature_per_year": per_year.to_dicts(),
    }


# README and lineage.

PART_NOTES: Final[dict[str, PartNotes]] = {
    "entsoe": {
        "name": "ENTSO-E actual total load and day-ahead total load forecast, France",
        "page": "https://transparency.entsoe.eu/",
        "source": ENTSOE_URL,
        "request": "documentType A65, processType A16 and A01, outBiddingZone "
        "10YFR-RTE------C, one request per month, 2015 to 2022",
        "variables": ["actual_mw", "day_ahead_mw"],
        "columns": {
            "time": "Start of the hour, UTC (timezone-aware). Every hour of the span has a row.",
            "actual_mw": "ENTSO-E actual total load, mean of the hour's values, MW.",
            "day_ahead_mw": "RTE's day-ahead total load forecast, mean of the hour's values, MW.",
            "actual_values, day_ahead_values": "How many source values the hour averages.",
            "actual_filled, day_ahead_filled": "True where a value was forward-filled from the "
            "position before, as curve type A03 prescribes.",
            "actual_resolution_minutes, day_ahead_resolution_minutes": "The source resolution.",
        },
        "docs": {
            "ENTSO-E detailed data description": "https://eepublicdownloads.entsoe.eu/"
            "clean-documents/mc-documents/transparency-platform/MOP/"
            "DetailedDescriptionDocument.pdf"
        },
        "gotchas": [
            (
                "Curve type A03 omits a position whose value repeats the one before; the parser "
                "fills it forward and sets the `_filled` flag. Some filled hours look like "
                "artefacts (the review of this script found the fill at 2016-03-27 00:00 UTC "
                "off by 1.76 GW), so a build may drop filled hours."
            ),
            (
                "An hour that ENTSO-E does not cover at all (for example 2019-10-27 00:00 UTC) "
                "has a row with null values."
            ),
            (
                "In 2015 to 2022 the day-ahead forecast is one value per hour, which matches "
                "éCO2mix's `prevision_j1` at minute 15 of the hour, not the hour's mean."
            ),
        ],
    },
    "eco2mix-national": {
        "name": "éCO2mix consolidated national data",
        "page": "https://odre.opendatasoft.com/explore/dataset/eco2mix-national-cons-def/",
        "source": ODRE_URL,
        "request": "eco2mix-national-cons-def, CSV export per month, 2015 to 2023",
        "variables": ["consommation", "prevision_j1", "prevision_j"],
        "columns": {
            "time": "date_heure as served, UTC (timezone-aware).",
            "consommation": "Consumption, MW; only on minutes 00 and 30.",
            "prevision_j1": "RTE's day-ahead forecast, MW, every 15 minutes.",
            "prevision_j": "RTE's same-day forecast, MW, every 15 minutes.",
        },
        "docs": {"ODRÉ": "https://odre.opendatasoft.com/"},
        "gotchas": [
            (
                "Consumption is labelled 30 minutes late (the France study's data problem 5); "
                "`offsets` checks the shift month by month. The forecast columns are on time."
            ),
            (
                "Consumption is null on every minute-15 and minute-45 row, so about half its rows "
                "are null by design."
            ),
            (
                "Each spring clock change repeats the UTC hour 01:00 to 02:00, the first copy "
                "holding the previous hour's values; the combine keeps the second copy. Each "
                "autumn clock change misses the UTC hour 00:00 to 01:00, which stays absent."
            ),
        ],
    },
    "eco2mix-regional": {
        "name": "éCO2mix consolidated regional data",
        "page": "https://odre.opendatasoft.com/explore/dataset/eco2mix-regional-cons-def/",
        "source": ODRE_URL,
        "request": "eco2mix-regional-cons-def, CSV export per month, 2013 to 2023",
        "variables": ["consommation"],
        "columns": {
            "code_insee_region": "INSEE region code.",
            "time": "date_heure as served, UTC (timezone-aware), every 30 minutes.",
            "consommation": "Consumption, MW.",
        },
        "docs": {"ODRÉ": "https://odre.opendatasoft.com/"},
        "gotchas": [
            "Consumption is probably labelled 30 minutes late, as in the national file.",
            "The clock-change duplicates and gaps of the national file occur in every région.",
        ],
    },
    "stations": {
        "name": "Météo-France hourly station data, the France study's 240 stations",
        "page": "https://meteo.data.gouv.fr/datasets/6569b4473bedf2e7abad3b72",
        "source": "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/",
        "request": "H_<dept>_2010-2019 and H_<dept>_previous-2020-2024 files, cut to the "
        "stations and to 2015 to 2023",
        "variables": list(STATION_VALUE_COLUMNS),
        "columns": {
            "station_id": "Météo-France station number.",
            "time": "Hour label as in the file, UTC (timezone-aware).",
            "T": "Temperature, °C.",
            "U": "Relative humidity, %.",
            "GLO_w_m2": "Global radiation, mean W/m² over the hour ending at the label.",
            "INS": "Sunshine duration, minutes in the hour.",
            "VV": "Visibility, m.",
            "region": "INSEE region code.",
            "weight": "The station's share of its region's population, fixed from 2024 to 2026.",
        },
        "docs": {"Météo-France open data": "https://meteo.data.gouv.fr/"},
        "gotchas": [
            (
                "The weights are fixed shares from the France study; a build must renormalise them "
                "in hours where a station has no temperature."
            ),
            "The quality flags of the source files are not kept.",
        ],
    },
    "offsets": {
        "name": "Best label shift of éCO2mix national consumption against ENTSO-E's load",
        "page": "https://odre.opendatasoft.com/explore/dataset/eco2mix-national-cons-def/",
        "source": "derived from the entsoe and eco2mix-national parts",
        "request": "no request; computed from the two parts",
        "variables": ["shift_min", "mae_mw"],
        "columns": {
            "month": "Calendar month, YYYY-MM.",
            "shift_min": "Minutes added to éCO2mix's labels that minimise the hourly difference.",
            "mae_mw": "Mean absolute difference from ENTSO-E's actual load at that shift, MW.",
        },
        "docs": {},
        "gotchas": ["A month whose best shift is not -30 minutes is listed in the lineage note."],
    },
}


def write_part_notes(*, out_dir: Path, part: str, summary: dict[str, object]) -> None:
    """Write the README and the lineage note of one part, from the part's validation summary."""
    product_dir = out_dir / part.split("-", maxsplit=1)[0]
    notes = PART_NOTES[part]
    write_lineage_note(
        product_dir=product_dir,
        source_address=notes["source"],
        request_description=notes["request"],
        variables=notes["variables"],
        extra={"validation": summary, "combined_at_utc": datetime.now(tz=UTC).isoformat()},
        filename=f"lineage_{part}.json",
    )
    write_readme(
        product_dir=product_dir,
        product_name=notes["name"],
        source_web_page=notes["page"],
        script_path=SCRIPT_PATH,
        columns=notes["columns"],
        missing_value_convention="Polars null; counts per column are in the lineage note's "
        "`validation` field.",
        gotchas=notes["gotchas"],
        external_docs=notes["docs"],
        lineage_filenames=[f"lineage_{part}.json"],
        filename=f"README_{part}.md",
    )


def run_part(
    *, part: str, client: httpx.Client, out_dir: Path, france_study_dir: Path, smoke: bool
) -> dict[str, object]:
    """Run one part and return its validation summary.

    Args:
        part: The part to run: `entsoe`, `eco2mix-national`, `eco2mix-regional`, `stations`, or
            `offsets`.
        client: The HTTP client to send the requests with.
        out_dir: The output folder.
        france_study_dir: The France study's folder, read by the `stations` part.
        smoke: If true, fetch only one chunk.

    Returns:
        The part's validation summary.
    """
    if part == "entsoe":
        return run_entsoe(client=client, out_dir=out_dir, smoke=smoke)
    if part == "stations":
        return run_stations(
            client=client, out_dir=out_dir, france_study_dir=france_study_dir, smoke=smoke
        )
    if part == "offsets":
        return run_offsets(out_dir=out_dir)
    return run_eco2mix(
        client=client, out_dir=out_dir, level=part.removeprefix("eco2mix-"), smoke=smoke
    )


def main() -> None:
    """Run the parts named on the command line, and exit non-zero if any part failed."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--part", choices=get_args(PartType), required=True)
    parser.add_argument("--france-study-dir", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out_dir = SMOKE_DIR if args.smoke else BACKFILL_DIR
    parts = (
        ["entsoe", "eco2mix-national", "eco2mix-regional", "stations", "offsets"]
        if args.part == "all"
        else [args.part]
    )
    failed: list[str] = []
    with httpx.Client(headers={"User-Agent": "ocf-research-download"}) as client:
        for part in parts:
            try:
                summary = run_part(
                    part=part,
                    client=client,
                    out_dir=out_dir,
                    france_study_dir=args.france_study_dir,
                    smoke=args.smoke,
                )
            except SecretSafeError, ValueError, OSError, pl.exceptions.PolarsError:
                print(f"{part}: FAILED", flush=True)
                traceback.print_exc()
                failed.append(part)
                continue
            print(json.dumps({part: summary}, default=str, indent=1), flush=True)
            write_part_notes(out_dir=out_dir, part=part, summary=summary)
    if failed:
        print(f"Failed parts: {failed}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
