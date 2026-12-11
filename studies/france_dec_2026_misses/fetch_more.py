"""Download the longer temperature history and the day-ahead price for the France study.

Run: `PYTHONPATH=studies/france_dec_2026_misses uv run python
studies/france_dec_2026_misses/fetch_more.py --part all`. Add `--smoke` for a tiny run that fetches
one département, one weather-model chunk, and one month of prices, and writes under
`.claude/worktrees/scratch_fr_fetch2/` instead of the study's data folder.

Three parts, each run on request with `--part temperature|forecast|prices|all`:

- `temperature`: Météo-France's open hourly station files (Licence Ouverte 2.0) for the
  départements that hold a selected temperature station, January 2024 to 10 December 2026, cut to
  the selected stations and to temperature, humidity, radiation, sunshine, and visibility.
- `forecast`: Open-Meteo's Previous Runs API, the temperature and the shortwave radiation at the
  study's twelve region points as forecast two days ahead (`_previous_day2`) by every weather model
  but ICON-D2, and as forecast one day ahead (`_previous_day1`) where that is not on disk yet.
  Radiation rides in the same requests, which Open-Meteo counts as the same number of calls.
- `prices`: the French day-ahead electricity price from Energy-Charts (CC BY 4.0, Bundesnetzagentur
  | SMARD.de), one request per month.

`--part probe` sends about 35 one-day requests to find where each weather model's archive starts.
`--max-calls N` caps the weighted Open-Meteo calls of one run (default 90% of the daily limit).

Every request is cached under the study's `inputs/` folder, so a rerun sends no request for a chunk
already on disk. Each part validates what it wrote, and the script ends by writing
`README_more.md` and `lineage_more.json`.
"""

import argparse
import gzip
import json
import shutil
import time
from collections import deque
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final, Literal, get_args

import httpx
import polars as pl
from fetch_data import (
    INPUTS_DIR,
    MODELS,
    PREVIOUS_RUNS_URL,
    REGIONS,
    _get,
    _month_starts,
)
from fetch_extra import (
    EXTRA_MODELS,
    GLO_J_PER_CM2_TO_W_PER_M2,
    MF_URL,
    _write_parquet,
    _write_text,
)
from studies.sources import WEATHER_FOLDER

PartType = Literal["temperature", "forecast", "prices", "probe", "all"]

HISTORY_FIRST_DAY: Final[date] = date(2024, 1, 1)
HISTORY_LAST_DAY: Final[date] = date(2026, 12, 10)
SCRATCH_DIR: Final[Path] = (
    Path(__file__).resolve().parents[2] / ".claude/worktrees/scratch_fr_fetch2"
)
"""Where `--smoke` writes, so a smoke run never touches the study's data folder."""

# Part 1: station temperature history.
MF_PREVIOUS_URL: Final[str] = MF_URL.replace("latest-2025-2026", "previous-2020-2024")
"""The Météo-France file of 2020 to 2024, next to the `latest-2025-2026` file of `MF_URL`."""
STATION_FILE_KINDS: Final[tuple[str, ...]] = ("previous", "latest")
"""The two file kinds, in the order they are read. A row in both is taken from `latest`."""
STATION_VALUE_COLUMNS: Final[tuple[str, ...]] = ("T", "U", "GLO", "INS", "VV")
STATION_PLAUSIBLE_T_C: Final[tuple[float, float]] = (-35.0, 45.0)
"""Hourly temperatures outside this range in mainland France are counted as implausible."""
STATION_MIN_ROWS_FRACTION: Final[float] = 0.5
"""A station with a smaller share of the hours from its first to its last report is listed as
patchy in the README."""

# Part 2: region-point temperature forecasts.
FORECAST_MODELS_DAY2_ONLY: Final[tuple[str, ...]] = MODELS
"""The three original weather models, whose day-ahead temperature already sits in `inputs/weather/`
from 25 January 2024, so only the two-day-ahead temperature and radiation are fetched."""
FORECAST_MODELS_DAY1_AND_DAY2: Final[tuple[str, ...]] = tuple(
    model for model in EXTRA_MODELS if model != "icon_d2"
)
"""The extra weather models, whose day-ahead temperature and radiation on disk start in November
2025, so the day-ahead and two-day-ahead temperature and radiation are fetched. ICON-D2 is left
out."""
FORECAST_FOLDER: Final[str] = "weather_day2_temp"
DAY1_TEMPERATURE: Final[tuple[str, str]] = ("temperature_2m", "_previous_day1")
DAY2_TEMPERATURE: Final[tuple[str, str]] = ("temperature_2m", "_previous_day2")
DAY1_RADIATION: Final[tuple[str, str]] = ("shortwave_radiation", "_previous_day1")
DAY2_RADIATION: Final[tuple[str, str]] = ("shortwave_radiation", "_previous_day2")
FORECAST_FIRST_SERVED: Final[dict[str, date]] = {
    "ecmwf_aifs025_single": date(2025, 2, 16),
    "ukmo_global_deterministic_10km": date(2024, 7, 16),
    "knmi_harmonie_arome_europe": date(2024, 6, 16),
}
"""A day on or before which each weather model serves nothing at the region points, plus one. The
probe found no data on the earlier day and data on the later one: AIFS on 15 February and 15 March
2025, UKMO on 15 July and 15 August 2024, HARMONIE on 15 June and 15 July 2024. A chunk that ends
before this day is not requested. The other weather models serve from February 2024 or earlier."""
NO_DAY2_MODELS: Final[tuple[str, ...]] = ("meteofrance_arome_france", "knmi_harmonie_arome_europe")
"""Weather models whose `_previous_day2` columns were null on every probe day. UKMO serves
`_previous_day2` temperature but not radiation, and its radiation is patchy at day 1 as well."""
EXTRA_ON_DISK_FROM: Final[date] = date(2025, 11, 1)
"""`weather_extra/` holds the extra weather models' `_previous_day1` temperature and radiation from
this day, so a weather model without a day-2 forecast needs no request from this day on."""
PROBE_DAYS: Final[tuple[date, ...]] = (
    date(2024, 2, 15),
    date(2024, 8, 15),
    date(2025, 2, 15),
    date(2025, 8, 15),
)
FORECAST_MIN_DAY2_SHARE: Final[float] = 0.95
FORECAST_LEAD_MAX_MEAN_ABS_DIFF_C: Final[float] = 3.0
FORECAST_LEAD_MIN_CORRELATION: Final[float] = 0.95
FORECAST_PLAUSIBLE_RADIATION_W_M2: Final[tuple[float, float]] = (0.0, 1_400.0)
FORECAST_MAX_IMPLAUSIBLE_SHARE: Final[float] = 0.005
"""Open-Meteo serves isolated radiation spikes and small negatives (ARPEGE up to 2,870 W/m² in
January 2025, HARMONIE up to 2,084 W/m² on 10 December 2025, IFS day 2 down to -7 W/m²), at most
0.04% of one weather model's values. A larger share of out-of-range values means a unit or column
error."""
OPEN_METEO_LIMIT_PER_MINUTE: Final[int] = 600
OPEN_METEO_LIMIT_PER_HOUR: Final[int] = 5_000
OPEN_METEO_LIMIT_PER_DAY: Final[int] = 10_000
OPEN_METEO_SAFETY_FACTOR: Final[float] = 0.9
"""Spend at most this share of each Open-Meteo limit, because other sessions share the quota."""
OPEN_METEO_DAYS_PER_CALL_UNIT: Final[int] = 14
OPEN_METEO_VARIABLES_PER_CALL_UNIT: Final[int] = 10
"""Open-Meteo counts a request as more than one call when it asks for more than 10 variables or
more than 14 days. A quarter of a year with two variables counts as `ceil(90 / 14)` = 7 calls."""
FORECAST_PLAUSIBLE_T_C: Final[tuple[float, float]] = (-40.0, 50.0)

# Part 3: day-ahead price.
ENERGY_CHARTS_PRICE_URL: Final[str] = "https://api.energy-charts.info/price"
PRICE_LICENCE: Final[str] = "CC BY 4.0, Bundesnetzagentur | SMARD.de"
PRICE_PLAUSIBLE_EUR_MWH: Final[tuple[float, float]] = (-500.0, 4_000.0)
"""The day-ahead price band that the harmonised European market allows is -500 to 4,000 EUR/MWh."""


def _paths(*, smoke: bool) -> tuple[Path, Path]:
    """Return the folder this run writes to, and the study's own `inputs/` folder it reads from."""
    return (SCRATCH_DIR if smoke else INPUTS_DIR), INPUTS_DIR


def _naive(*, day: date, hour: int = 0) -> datetime:
    """Return `day` at `hour` as a timezone-naive datetime, the dtype of every UTC column here."""
    return datetime(day.year, day.month, day.day, hour, tzinfo=UTC).replace(tzinfo=None)


def _quarter_ranges(*, first: date, last: date) -> list[tuple[date, date]]:
    """Return the first and last day of each calendar quarter from `first` to `last`."""
    months = _month_starts(first=first, last=last)
    ranges: list[tuple[date, date]] = []
    for i in range(0, len(months), 3):
        block = months[i : i + 3]
        end = (block[-1].replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        ranges.append((max(block[0], first), min(end, last)))
    return ranges


def _month_end(*, month: date) -> date:
    """Return the last day of the calendar month that starts on `month`."""
    return (month.replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)


# ---------------------------------------------------------------------------------------------
# Part 1: station temperature history
# ---------------------------------------------------------------------------------------------


def _selected_stations(*, study_inputs: Path) -> pl.DataFrame:
    """Read the selected temperature stations, with their région, weight, and département."""
    return pl.read_parquet(study_inputs / "temperature_stations.parquet").select(
        "NUM_POSTE", "region", "weight", dept=pl.col("NUM_POSTE").str.slice(0, 2)
    )


def _download_to_disk(*, client: httpx.Client, url: str, path: Path) -> bool:
    """Stream `url` to `path` through a temporary file; return False on an HTTP 404."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    for attempt in range(6):
        try:
            with client.stream("GET", url, timeout=300.0, follow_redirects=True) as response:
                if response.status_code == 404:
                    return False
                if response.status_code in (429, 500, 502, 503):
                    time.sleep(20 * (attempt + 1))
                    continue
                response.raise_for_status()
                with tmp.open("wb") as handle:
                    for chunk in response.iter_bytes(chunk_size=1 << 20):
                        handle.write(chunk)
        except httpx.TransportError:
            time.sleep(5 * (attempt + 1))
            continue
        tmp.replace(path)
        return True
    raise RuntimeError(f"Gave up on {url}")


def _filter_station_file(*, gz_path: Path, stations: list[str], kind: str) -> pl.DataFrame:
    """Decompress one Météo-France file to disk, and keep the selected stations' hourly values.

    The decompressed file can be several hundred megabytes, so it is scanned lazily and deleted
    straight afterwards. All columns are read as text and cast afterwards, because the files mix
    empty strings and numbers.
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
    return frame.with_columns(
        time=(pl.col("AAAAMMJJHH") + "00").str.to_datetime("%Y%m%d%H%M"),
        file_kind=pl.lit(kind),
        **{
            c: pl.col(c).cast(pl.Float64, strict=False)
            if c in present
            else pl.lit(None, pl.Float64)
            for c in STATION_VALUE_COLUMNS
        },
    ).drop("AAAAMMJJHH")


def fetch_station_department(
    *, client: httpx.Client, out_dir: Path, dept: str, stations: list[str]
) -> tuple[Path, dict[str, object]]:
    """Fetch both files of one département, and write its selected stations' history.

    The `previous-2020-2024` and `latest-2025-2026` rows are stacked and a (station, time) row that
    appears in both is taken from `latest`. A département whose `previous` file does not exist
    (HTTP 404) is recorded in the returned note, and the history then starts in 2025 there.
    """
    path = out_dir / "station_history" / f"H_{dept}.parquet"
    note_path = path.with_suffix(".json")
    if path.exists() and note_path.exists():
        return path, json.loads(note_path.read_text())
    work = out_dir / "station_history" / "_raw"
    frames: list[pl.DataFrame] = []
    missing_kinds: list[str] = []
    for kind, url in (
        ("previous", MF_PREVIOUS_URL.format(dept=dept)),
        ("latest", MF_URL.format(dept=dept)),
    ):
        gz_path = work / f"H_{dept}_{kind}.csv.gz"
        if not _download_to_disk(client=client, url=url, path=gz_path):
            missing_kinds.append(kind)
            continue
        frames.append(_filter_station_file(gz_path=gz_path, stations=stations, kind=kind))
        gz_path.unlink()
    if "latest" in missing_kinds:
        raise RuntimeError(f"Département {dept}: the latest-2025-2026 file is missing (404)")
    frame = (
        pl.concat(frames, how="diagonal")
        .filter(pl.col("time") >= _naive(day=HISTORY_FIRST_DAY))
        .with_columns(
            file_rank=pl.when(pl.col("file_kind") == "latest").then(1).otherwise(0),
            glo_w_m2=pl.col("GLO") * GLO_J_PER_CM2_TO_W_PER_M2,
        )
        .sort("NUM_POSTE", "time", "file_rank")
        .unique(subset=["NUM_POSTE", "time"], keep="last", maintain_order=True)
        .drop("file_rank")
    )
    note: dict[str, object] = {
        "dept": dept,
        "missing_file_kinds": missing_kinds,
        "rows": frame.height,
        "stations_with_rows": frame["NUM_POSTE"].n_unique(),
        "stations_expected": len(stations),
    }
    _write_parquet(frame=frame.drop("file_kind"), path=path)
    _write_text(text=json.dumps(note), path=note_path)
    return path, note


def combine_station_history(*, out_dir: Path, study_inputs: Path) -> pl.DataFrame:
    """Join the per-département files to the station list and write the combined parquet."""
    stations = _selected_stations(study_inputs=study_inputs).select(
        pl.col("NUM_POSTE").alias("station_id"), "region", "weight"
    )
    files = sorted((out_dir / "station_history").glob("H_*.parquet"))
    combined = (
        pl.read_parquet(files)
        .rename({"NUM_POSTE": "station_id"})
        .join(stations, on="station_id", how="inner")
        .select(
            "station_id",
            "time",
            "region",
            "weight",
            "T",
            "U",
            pl.col("glo_w_m2").alias("GLO_w_m2"),
            "INS",
            "VV",
        )
        .sort("station_id", "time")
    )
    _write_parquet(frame=combined, path=out_dir / "station_temperature_history.parquet")
    return combined


def validate_station_history(
    *, combined: pl.DataFrame, expected_stations: int
) -> dict[str, object]:
    """Check the combined station history, per the `data-validation` checklist.

    Returns the measured facts. Raises on duplicate (station, time) keys and on a station count
    above the expected one. Gaps, nulls, implausible values, and the hour-of-day profile are
    reported, because a missing hour is a fact about the source rather than a defect of the fetch.
    """
    duplicates = combined.height - combined.select("station_id", "time").unique().height
    if duplicates:
        raise RuntimeError(f"{duplicates} duplicate (station, time) rows in the station history")
    stations = combined["station_id"].n_unique()
    if stations > expected_stations:
        raise RuntimeError(f"{stations} stations found, {expected_stations} expected")
    low, high = STATION_PLAUSIBLE_T_C
    per_station = combined.group_by("station_id").agg(
        pl.col("time").min().alias("first"),
        pl.col("time").max().alias("last"),
        pl.len().alias("rows"),
        pl.col("T").is_not_null().sum().alias("t_rows"),
    )
    per_station = per_station.with_columns(
        possible=((pl.col("last") - pl.col("first")).dt.total_hours() + 1)
    ).with_columns(share=pl.col("t_rows") / pl.col("possible"))
    # A temperature climatology peaks in the afternoon, so a label shifted by hours shows up here.
    hourly_profile = (
        combined.filter(pl.col("T").is_not_null())
        .group_by(pl.col("time").dt.hour().alias("hour"))
        .agg(pl.col("T").mean())
        .sort("hour")
    )
    peak_hour = int(hourly_profile.sort("T", descending=True)["hour"][0])
    return {
        "rows": combined.height,
        "stations_with_rows": stations,
        "stations_expected": expected_stations,
        "duplicate_keys": duplicates,
        "first_time": str(combined["time"].min()),
        "last_time": str(combined["time"].max()),
        "null_counts": combined.select(pl.all().null_count()).row(0, named=True),
        "t_below_plausible": combined.filter(pl.col("T") < low).height,
        "t_above_plausible": combined.filter(pl.col("T") > high).height,
        "t_min": combined["T"].min(),
        "t_max": combined["T"].max(),
        "mean_t_peak_hour_utc": peak_hour,
        "stations_with_t_share_below_half": per_station.filter(
            pl.col("share") < STATION_MIN_ROWS_FRACTION
        )["station_id"].to_list(),
        "stations_starting_after_2024_02_01": per_station.filter(
            pl.col("first") > _naive(day=date(2024, 2, 1))
        )["station_id"].to_list(),
        "stations_last_before_2026_12_09": per_station.filter(
            pl.col("last") < _naive(day=date(2026, 12, 9))
        )["station_id"].to_list(),
    }


def run_temperature(*, smoke: bool) -> dict[str, object]:
    """Fetch, combine, and validate the station temperature history."""
    out_dir, study_inputs = _paths(smoke=smoke)
    stations = _selected_stations(study_inputs=study_inputs)
    depts = sorted(stations["dept"].unique().to_list())
    if smoke:
        depts = depts[:1]
        stations = stations.filter(pl.col("dept").is_in(depts))
    print(
        f"temperature: {len(depts)} départements, 2 files each, {2 * len(depts)} downloads",
        flush=True,
    )
    notes: list[dict[str, object]] = []
    with httpx.Client() as client:
        for dept in depts:
            wanted = stations.filter(pl.col("dept") == dept)["NUM_POSTE"].to_list()
            _, note = fetch_station_department(
                client=client, out_dir=out_dir, dept=dept, stations=wanted
            )
            notes.append(note)
            print(f"temperature: département {dept} done", flush=True)
    combined = combine_station_history(out_dir=out_dir, study_inputs=study_inputs)
    result = validate_station_history(combined=combined, expected_stations=stations.height)
    result["department_notes"] = notes
    return result


# ---------------------------------------------------------------------------------------------
# Part 2: region-point temperature forecasts
# ---------------------------------------------------------------------------------------------


class CallBudget:
    """Pace Open-Meteo requests so the minute, hour, and day limits are never reached.

    Each request carries a weight, the number of calls Open-Meteo counts it as. The budget sleeps
    until the rolling minute and hour windows have room, and raises once the day's budget is spent,
    so the run can resume tomorrow from its cache.
    """

    def __init__(self, *, max_calls: int) -> None:
        """Start with no calls recorded and a cap of `max_calls` weighted calls for this run."""
        self._history: deque[tuple[float, int]] = deque()
        self._day_total = 0
        self._per_minute = int(OPEN_METEO_LIMIT_PER_MINUTE * OPEN_METEO_SAFETY_FACTOR)
        self._per_hour = int(OPEN_METEO_LIMIT_PER_HOUR * OPEN_METEO_SAFETY_FACTOR)
        self._per_day = max_calls

    def _spent(self, *, window_s: float) -> int:
        """Return the weight spent in the last `window_s` seconds."""
        now = time.monotonic()
        return sum(weight for stamp, weight in self._history if now - stamp < window_s)

    def wait_for(self, *, weight: int) -> None:
        """Block until a request of `weight` fits all three limits; raise if the day's is spent."""
        if self._day_total + weight > self._per_day:
            raise SystemExit(
                f"Budget of {self._per_day} Open-Meteo calls spent; rerun to resume from the cache"
            )
        while (
            self._spent(window_s=60) + weight > self._per_minute
            or self._spent(window_s=3_600) + weight > self._per_hour
        ):
            time.sleep(5)
        self._history.append((time.monotonic(), weight))
        self._day_total += weight
        while self._history and time.monotonic() - self._history[0][0] > 3_600:
            self._history.popleft()


def _request_weight(*, first: date, last: date, n_variables: int) -> int:
    """Return how many calls Open-Meteo counts one request as."""
    days = (last - first).days + 1
    unit_days = -(-days // OPEN_METEO_DAYS_PER_CALL_UNIT)
    unit_variables = -(-n_variables // OPEN_METEO_VARIABLES_PER_CALL_UNIT)
    return max(1, unit_days) * max(1, unit_variables)


def _forecast_jobs(
    *, out_dir: Path, first: date, last: date, only_missing: bool
) -> list[tuple[str, str, date, date, tuple[tuple[str, str], ...]]]:
    """List every (model, region, first day, last day, variables) request the run needs.

    A chunk that ends before its weather model's archive starts is left out, and so is a chunk from
    `EXTRA_ON_DISK_FROM` on for a weather model without day-2 forecasts, because its day-ahead data
    is on disk already. With `only_missing`, a chunk whose file exists is left out as well.
    """
    jobs: list[tuple[str, str, date, date, tuple[tuple[str, str], ...]]] = []
    for block_first, block_last in _quarter_ranges(first=first, last=last):
        for model, variables in (
            *((m, (DAY2_TEMPERATURE, DAY2_RADIATION)) for m in FORECAST_MODELS_DAY2_ONLY),
            *(
                (m, (DAY1_TEMPERATURE, DAY2_TEMPERATURE, DAY1_RADIATION, DAY2_RADIATION))
                for m in FORECAST_MODELS_DAY1_AND_DAY2
            ),
        ):
            if block_last < FORECAST_FIRST_SERVED.get(model, first):
                continue
            if model in NO_DAY2_MODELS and block_first >= EXTRA_ON_DISK_FROM:
                continue
            for region in REGIONS:
                path = _forecast_path(
                    out_dir=out_dir, model=model, region=region, first=block_first, last=block_last
                )
                if not (only_missing and path.exists()):
                    jobs.append((model, region, block_first, block_last, variables))
    return jobs


def _forecast_path(*, out_dir: Path, model: str, region: str, first: date, last: date) -> Path:
    """Return the cache file of one weather model, region, and date range."""
    return out_dir / FORECAST_FOLDER / f"{model}_{region}_{first:%Y-%m-%d}_{last:%Y-%m-%d}.parquet"


def _send_previous_runs(
    *, client: httpx.Client, params: dict[str, str | int | float]
) -> dict | None:
    """Send one Previous Runs request; return None outside a weather model's domain.

    Raises `SystemExit` on Open-Meteo's daily limit, which other sessions share, so a rerun after
    00:00 UTC resumes from the cache instead of sleeping for hours against a refusing server.
    """
    for attempt in range(8):
        try:
            response = client.get(PREVIOUS_RUNS_URL, params=params, timeout=120.0)
        except httpx.TransportError:
            time.sleep(5 * (attempt + 1))
            continue
        if response.status_code == 429:
            reason = response.text.lower()
            if "daily" in reason:
                raise SystemExit("Open-Meteo daily limit reached; rerun after 00:00 UTC to resume")
            time.sleep(900 if "hourly" in reason else 65)
            continue
        if response.status_code == 400 and "No data is available" in response.text:
            return None
        if response.status_code in (500, 502, 503):
            time.sleep(60 * (attempt + 1))
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError(f"Gave up on {PREVIOUS_RUNS_URL} {params}")


def fetch_forecast_chunk(
    *,
    client: httpx.Client,
    budget: CallBudget,
    out_dir: Path,
    model: str,
    region: str,
    first: date,
    last: date,
    variables: tuple[tuple[str, str], ...],
) -> Path:
    """Fetch one weather model's earlier-run temperature and radiation at one point and date range.

    The file layout matches `inputs/weather_day2/`: `time`, one column per variable named variable
    plus suffix, `source`, and `region`. A weather model that has no data at the point, or before
    its archive starts, gives null columns, as in `fetch_extra.fetch_model_chunk`.
    """
    path = _forecast_path(out_dir=out_dir, model=model, region=region, first=first, last=last)
    if path.exists():
        return path
    _, latitude, longitude = REGIONS[region]
    names = [f"{name}{suffix}" for name, suffix in variables]
    budget.wait_for(weight=_request_weight(first=first, last=last, n_variables=len(names)))
    response = _send_previous_runs(
        client=client,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "start_date": f"{first:%Y-%m-%d}",
            "end_date": f"{last:%Y-%m-%d}",
            "timezone": "GMT",
            "models": model,
            "hourly": ",".join(names),
        },
    )
    if response is None:
        hours = pl.datetime_range(
            _naive(day=first),
            _naive(day=last, hour=23),
            interval="1h",
            eager=True,
        )
        payload = {"time": hours.dt.strftime("%Y-%m-%dT%H:%M").to_list()}
    else:
        payload = response["hourly"]
    frame = pl.DataFrame(
        {
            "time": pl.Series(payload["time"]).str.to_datetime("%Y-%m-%dT%H:%M"),
            **{
                name: pl.Series(
                    payload.get(name) or [None] * len(payload["time"]), dtype=pl.Float64
                )
                for name in names
            },
        }
    ).with_columns(source=pl.lit(model), region=pl.lit(region))
    _write_parquet(frame=frame, path=path)
    return path


def _check_lead_time(*, frame: pl.DataFrame, study_inputs: Path) -> dict[str, float]:
    """Compare ECMWF IFS's two-day-ahead temperature with its day-ahead temperature in `weather/`.

    A shifted time axis or a wrong column would break the agreement, which no other check sees.
    Returns the mean absolute difference and the correlation; raises where either is out of bounds.
    """
    forecast = frame.filter(pl.col("source") == "ecmwf_ifs025").select(
        "region", "time", "temperature_2m_previous_day2"
    )
    if forecast.is_empty():
        return {}
    day1 = pl.concat(
        [
            pl.read_parquet(f, columns=["region", "time", "temperature_2m"])
            for f in sorted((study_inputs / WEATHER_FOLDER).glob("ecmwf_ifs025_*.parquet"))
        ]
    ).select("region", "time", day1="temperature_2m")
    joined = forecast.join(day1, on=["region", "time"], how="inner").drop_nulls()
    if joined.is_empty():
        raise RuntimeError("No hour where IFS's day-1 and day-2 temperature can be compared")
    mean_abs_diff = joined.select((pl.col("temperature_2m_previous_day2") - pl.col("day1")).abs())
    corr = joined.select(pl.corr("temperature_2m_previous_day2", "day1")).item()
    mad = float(mean_abs_diff.mean().item())
    if mad > FORECAST_LEAD_MAX_MEAN_ABS_DIFF_C or corr < FORECAST_LEAD_MIN_CORRELATION:
        raise RuntimeError(
            f"IFS day-2 vs day-1 temperature: mean abs diff {mad}, correlation {corr}"
        )
    return {"ifs_day2_vs_day1_mean_abs_diff_c": mad, "ifs_day2_vs_day1_correlation": float(corr)}


def validate_forecast(
    *, out_dir: Path, study_inputs: Path, expected: list[tuple[str, str, date, date]]
) -> dict[str, object]:
    """Check the fetched forecasts, raising on a short, implausible, or all-null result.

    `expected` lists the (model, region, first day, last day) chunks that must be on disk.
    Raises on:
    a missing chunk, duplicate keys, a (model, region) pair without every expected hour, a
    share of values above 0.5% outside the plausible range for any weather model, a day-2 column
    under 95% filled for an original weather model from April 2024, a chunk of an original weather
    model under half filled, and a day-2 temperature that disagrees with day-1.
    """
    missing = [
        (m, r, f, ls)
        for m, r, f, ls in expected
        if not _forecast_path(out_dir=out_dir, model=m, region=r, first=f, last=ls).exists()
    ]
    if missing:
        raise RuntimeError(f"{len(missing)} expected chunks are not on disk, e.g. {missing[:3]}")
    files = sorted((out_dir / FORECAST_FOLDER).glob("*.parquet"))
    frame = pl.concat([pl.read_parquet(f) for f in files], how="diagonal")
    duplicates = frame.height - frame.select("source", "region", "time").unique().height
    if duplicates:
        raise RuntimeError(f"{duplicates} duplicate (source, region, time) rows in forecasts")
    expected_hours: dict[tuple[str, str], int] = {}
    for model, region, first, last in expected:
        key = (model, region)
        expected_hours[key] = expected_hours.get(key, 0) + ((last - first).days + 1) * 24
    value_columns = [
        c for c in frame.columns if c.startswith(("temperature_2m", "shortwave_radiation"))
    ]
    per_pair = frame.group_by("source", "region").agg(pl.len().alias("rows"))
    wrong = [
        (
            row["source"],
            row["region"],
            row["rows"],
            expected_hours.get((row["source"], row["region"])),
        )
        for row in per_pair.iter_rows(named=True)
        if row["rows"] != expected_hours.get((row["source"], row["region"]))
    ]
    if wrong or per_pair.height != len(expected_hours):
        raise RuntimeError(f"Wrong hour counts (model, region, rows, expected): {wrong[:5]}")
    bounds = {
        c: FORECAST_PLAUSIBLE_T_C
        if c.startswith("temperature_2m")
        else FORECAST_PLAUSIBLE_RADIATION_W_M2
        for c in value_columns
    }
    implausible: dict[str, int] = {}
    too_many: list[tuple[str, str, int, int]] = []
    for c, (lo, hi) in bounds.items():
        per_source = (
            frame.group_by("source")
            .agg(bad=((pl.col(c) < lo) | (pl.col(c) > hi)).sum(), filled=pl.col(c).count())
            .filter(pl.col("filled") > 0)
        )
        implausible[c] = int(per_source["bad"].sum())
        too_many += [
            (row["source"], c, row["bad"], row["filled"])
            for row in per_source.iter_rows(named=True)
            if row["bad"] > FORECAST_MAX_IMPLAUSIBLE_SHARE * row["filled"]
        ]
    if too_many:
        raise RuntimeError(
            f"Implausible forecast values (model, column, count, filled): {too_many}"
        )
    # The three original weather models serve `_previous_day2` from February 2024 (IFS radiation
    # from March), so a low share means a broken fetch rather than a weather model without data.
    served = frame.filter(
        pl.col("source").is_in(FORECAST_MODELS_DAY2_ONLY),
        pl.col("time") >= _naive(day=date(2024, 4, 1)),
    )
    for column in ("temperature_2m_previous_day2", "shortwave_radiation_previous_day2"):
        share = served.group_by("source").agg(pl.col(column).is_not_null().mean().alias("share"))
        thin = share.filter(pl.col("share") < FORECAST_MIN_DAY2_SHARE)
        if thin.height:
            raise RuntimeError(f"{column} under 95% filled from April 2024:\n{thin}")
    chunk_fill = (
        served.group_by("source", "region", pl.col("time").dt.truncate("1q").alias("quarter"))
        .agg(
            pl.col("temperature_2m_previous_day2").is_not_null().mean().alias("t"),
            pl.col("shortwave_radiation_previous_day2").is_not_null().mean().alias("rad"),
        )
        .filter((pl.col("t") < 0.5) | (pl.col("rad") < 0.5))
    )
    if chunk_fill.height:
        raise RuntimeError(
            f"Original weather-model chunks under half filled from April 2024:\n{chunk_fill}"
        )
    # Extra weather models start at unknown dates, so their empty chunks are listed, not raised on.
    empty_extra_chunks = (
        frame.filter(~pl.col("source").is_in(FORECAST_MODELS_DAY2_ONLY))
        .group_by("source", "region", pl.col("time").dt.truncate("1q").alias("quarter"))
        .agg(pl.any_horizontal(*(pl.col(c).count() > 0 for c in value_columns)).alias("any"))
        .filter(~pl.col("any"))
        .select(pl.concat_str("source", "region", "quarter", separator=" "))
        .to_series()
        .to_list()
    )
    lead_check = _check_lead_time(frame=frame, study_inputs=study_inputs)
    coverage = (
        frame.group_by("source")
        .agg(*(pl.col(c).is_not_null().mean().alias(c) for c in value_columns))
        .sort("source")
        .to_dicts()
    )
    # Hour-of-day profile: temperature should peak in the afternoon, radiation around noon.
    peaks = {}
    for c in value_columns:
        profile = (
            frame.filter(pl.col(c).is_not_null())
            .group_by(pl.col("time").dt.hour().alias("hour"))
            .agg(pl.col(c).mean().alias("mean"))
            .sort("mean", descending=True)
        )
        peaks[c] = int(profile["hour"][0]) if profile.height else None
    return {
        "files": len(files),
        "rows": frame.height,
        "duplicate_keys": duplicates,
        "model_region_pairs": len(expected_hours),
        "expected_hours_per_pair_min": min(expected_hours.values()),
        "expected_hours_per_pair_max": max(expected_hours.values()),
        "ranges": {
            c: {"min": frame[c].min(), "max": frame[c].max(), "nulls": frame[c].null_count()}
            for c in value_columns
        },
        "implausible_counts": implausible,
        "all_null_chunks_of_extra_models": empty_extra_chunks,
        "non_null_share_per_model": coverage,
        "mean_peak_hour_utc": peaks,
        **lead_check,
    }


def run_forecast(*, smoke: bool, max_calls: int) -> dict[str, object]:
    """Fetch the missing region-point forecasts, and validate them."""
    out_dir, study_inputs = _paths(smoke=smoke)
    first, last = HISTORY_FIRST_DAY, HISTORY_LAST_DAY
    if smoke:
        first, last = date(2026, 12, 8), date(2026, 12, 9)
    needed = _forecast_jobs(out_dir=out_dir, first=first, last=last, only_missing=False)
    if smoke:
        smoke_models = (FORECAST_MODELS_DAY2_ONLY[0], "gfs_seamless")
        needed = [j for j in needed if j[0] in smoke_models and j[1] == "11"]
    jobs = [
        j
        for j in needed
        if not _forecast_path(
            out_dir=out_dir, model=j[0], region=j[1], first=j[2], last=j[3]
        ).exists()
    ]
    weights = [_request_weight(first=j[2], last=j[3], n_variables=len(j[4])) for j in jobs]
    print(
        f"forecast: {len(needed)} requests in all, {len(jobs)} still to send, counting as "
        f"{sum(weights)} calls (limits {OPEN_METEO_LIMIT_PER_MINUTE}/min, "
        f"{OPEN_METEO_LIMIT_PER_HOUR}/h, {OPEN_METEO_LIMIT_PER_DAY}/day; cap this run {max_calls})",
        flush=True,
    )
    budget = CallBudget(max_calls=max_calls)
    with httpx.Client() as client:
        for i, (model, region, block_first, block_last, variables) in enumerate(jobs, start=1):
            fetch_forecast_chunk(
                client=client,
                budget=budget,
                out_dir=out_dir,
                model=model,
                region=region,
                first=block_first,
                last=block_last,
                variables=variables,
            )
            if i % 50 == 0 or i == len(jobs):
                print(f"forecast: {i}/{len(jobs)} requests done", flush=True)
    result = validate_forecast(
        out_dir=out_dir,
        study_inputs=study_inputs,
        expected=[(j[0], j[1], j[2], j[3]) for j in needed],
    )
    result["requests_in_all"] = len(needed)
    result["requests_sent_this_run"] = len(jobs)
    result["weighted_calls_this_run"] = sum(weights)
    return result


def run_probe(*, max_calls: int) -> dict[str, object]:
    """Send one-day requests to find where each weather model's day-1 and day-2 data start.

    Asks for the temperature and radiation at both leads at region 11 on each of `PROBE_DAYS`, and
    for UKMO's day-2 temperature in December 2026. Prints and returns the non-null counts per
    weather model, day, and column. Counts about 35 calls of weight 1.
    """
    budget = CallBudget(max_calls=max_calls)
    columns = [
        f"{n}{x}" for n, x in (DAY1_TEMPERATURE, DAY2_TEMPERATURE, DAY1_RADIATION, DAY2_RADIATION)
    ]
    models = (*FORECAST_MODELS_DAY2_ONLY, *FORECAST_MODELS_DAY1_AND_DAY2)
    result: dict[str, object] = {}
    _, latitude, longitude = REGIONS["11"]
    with httpx.Client() as client:
        for model in models:
            for day in (*PROBE_DAYS, HISTORY_LAST_DAY - timedelta(days=2)):
                budget.wait_for(weight=1)
                response = _send_previous_runs(
                    client=client,
                    params={
                        "latitude": latitude,
                        "longitude": longitude,
                        "start_date": f"{day:%Y-%m-%d}",
                        "end_date": f"{day:%Y-%m-%d}",
                        "timezone": "GMT",
                        "models": model,
                        "hourly": ",".join(columns),
                    },
                )
                hourly = response["hourly"] if response else {}
                counts = {c: sum(v is not None for v in hourly.get(c, [])) for c in columns}
                result[f"{model} {day}"] = counts
                print(f"probe {model} {day}: {counts}", flush=True)
    return result


# ---------------------------------------------------------------------------------------------
# Part 3: day-ahead price
# ---------------------------------------------------------------------------------------------


def fetch_price_month(*, client: httpx.Client, out_dir: Path, month: date, last_day: date) -> Path:
    """Fetch one month of the French day-ahead price from Energy-Charts, unless it is cached.

    The API answers `unix_seconds` (the start of each market interval) and `price` (EUR/MWh).
    """
    path = out_dir / "prices" / "_month_cache" / f"day_ahead_fr_{month:%Y-%m}.parquet"
    if path.exists():
        return path
    end = min(_month_end(month=month), last_day)
    payload = _get(
        client=client,
        url=ENERGY_CHARTS_PRICE_URL,
        params={"bzn": "FR", "start": f"{month:%Y-%m-%d}", "end": f"{end:%Y-%m-%d}"},
    ).json()
    seconds = payload["unix_seconds"]
    prices = payload["price"]
    if len(seconds) != len(prices):
        raise RuntimeError(f"{month:%Y-%m}: {len(seconds)} timestamps but {len(prices)} prices")
    if not seconds:
        raise RuntimeError(f"{month:%Y-%m}: Energy-Charts returned no prices")
    frame = pl.DataFrame(
        {
            "time_utc": pl.from_epoch(pl.Series(seconds, dtype=pl.Int64), time_unit="s"),
            "price_eur_mwh": pl.Series(prices, dtype=pl.Float64),
        }
    )
    _write_parquet(frame=frame, path=path)
    return path


def combine_prices(*, out_dir: Path, months: list[date]) -> pl.DataFrame:
    """Join the monthly files, add the native resolution, and write the combined parquet.

    The resolution of a row is the gap to the next row, and the last row takes the gap before it,
    so a series that changes from hourly to 15-minute intervals records both.
    """
    files = [
        out_dir / "prices" / "_month_cache" / f"day_ahead_fr_{m:%Y-%m}.parquet" for m in months
    ]
    frame = (
        pl.concat([pl.read_parquet(f) for f in files])
        .unique(subset="time_utc", keep="last")
        .sort("time_utc")
    )
    gap = pl.col("time_utc").diff().dt.total_minutes()
    frame = frame.with_columns(
        resolution_minutes=gap.shift(-1).fill_null(gap).cast(pl.Int32),
    )
    _write_parquet(frame=frame, path=out_dir / "prices" / "day_ahead_fr.parquet")
    return frame


def validate_prices(*, frame: pl.DataFrame, first: date, last: date) -> dict[str, object]:
    """Check the price series: duplicates, gaps against the stated resolution, range, and nulls."""
    duplicates = frame.height - frame["time_utc"].n_unique()
    if duplicates:
        raise RuntimeError(f"{duplicates} duplicate timestamps in the price series")
    irregular = frame.filter(~pl.col("resolution_minutes").is_in([15, 30, 60]))
    # The market is hourly up to and including the first 15-minute row, whose step from the row
    # before is 60 minutes, and 15-minute afterwards. A row whose step differs is a gap.
    step = pl.col("time_utc").diff().dt.total_minutes()
    first_15 = frame.filter(pl.col("resolution_minutes") == 15)["time_utc"].min()
    expected_step = (
        pl.when(pl.col("time_utc") > first_15).then(15).otherwise(60)
        if first_15 is not None
        else pl.lit(60)
    )
    gaps = frame.filter(step.is_not_null(), step != expected_step)
    low, high = PRICE_PLAUSIBLE_EUR_MWH
    # The API reads its dates in Central European time, so the first row can start up to two hours
    # before the first UTC midnight and the last row ends up to two hours before the last one.
    first_time = frame.select(pl.col("time_utc").min()).item()
    last_time = frame.select(pl.col("time_utc").max()).item()
    coverage_ok = first_time <= _naive(day=first, hour=3) and last_time >= _naive(day=last, hour=20)
    if gaps.height or not coverage_ok:
        raise RuntimeError(
            f"Price series has {gaps.height} gaps or misses the span:\n{gaps.head(10)}"
        )
    hourly_profile = (
        frame.group_by(pl.col("time_utc").dt.hour().alias("hour"))
        .agg(pl.col("price_eur_mwh").mean())
        .sort("hour")
    )
    return {
        "rows": frame.height,
        "first_time_utc": str(frame["time_utc"].min()),
        "last_time_utc": str(frame["time_utc"].max()),
        "duplicate_timestamps": duplicates,
        "gap_rows": gaps.height,
        "irregular_resolution_rows": irregular.height,
        "rows_by_resolution_minutes": dict(
            frame.group_by("resolution_minutes").len().sort("resolution_minutes").iter_rows()
        ),
        "null_prices": frame["price_eur_mwh"].null_count(),
        "price_min": frame["price_eur_mwh"].min(),
        "price_max": frame["price_eur_mwh"].max(),
        "prices_outside_band": frame.filter(
            (pl.col("price_eur_mwh") < low) | (pl.col("price_eur_mwh") > high)
        ).height,
        "covers_requested_span": coverage_ok,
        "mean_price_peak_hour_utc": int(
            hourly_profile.sort("price_eur_mwh", descending=True)["hour"][0]
        ),
        "first_15_minute_row": str(
            frame.filter(pl.col("resolution_minutes") == 15)["time_utc"].min()
        ),
    }


def run_prices(*, smoke: bool) -> dict[str, object]:
    """Fetch, combine, and validate the day-ahead price."""
    out_dir, _ = _paths(smoke=smoke)
    first, last = HISTORY_FIRST_DAY, HISTORY_LAST_DAY
    if smoke:
        first, last = date(2025, 10, 1), date(2025, 10, 31)
    months = _month_starts(first=first, last=last)
    print(f"prices: {len(months)} monthly requests", flush=True)
    with httpx.Client() as client:
        for month in months:
            fetch_price_month(client=client, out_dir=out_dir, month=month, last_day=last)
            time.sleep(1.0)
    frame = combine_prices(out_dir=out_dir, months=months)
    return validate_prices(frame=frame, first=first, last=last)


# ---------------------------------------------------------------------------------------------
# README and lineage
# ---------------------------------------------------------------------------------------------


def write_readme_and_lineage(*, out_dir: Path, results: dict[str, dict[str, object]]) -> None:
    """Write `README_more.md` and `lineage_more.json`; every number comes from `results`."""
    lines = ["# More inputs for the France December 2026 study", ""]
    if "temperature" in results:
        station_file = out_dir / "station_temperature_history.parquet"
        schema = pl.read_parquet_schema(station_file)
        lines += [
            "## Station temperature history",
            "",
            (
                "Source: [Météo-France open hourly "
                "data](https://meteo.data.gouv.fr/datasets/6569b4473bedf2e7abad3b72), Licence"
                " Ouverte 2.0. Script: `studies/france_dec_2026_misses/fetch_more.py --part "
                "temperature`. The `previous-2020-2024` and `latest-2025-2026` files of each "
                "département are cut to the stations in `temperature_stations.parquet`, and a"
                " (station, time) row present in both files comes from `latest`."
            ),
            "",
            (
                "Columns of `station_temperature_history.parquet`: `station_id` (Météo-France"
                " station number), `time` (UTC, the hour label as in the file: radiation, "
                "sunshine, and visibility describe the hour that ends at the label), `region`"
                " (INSEE region code), `weight` (the station's share of its region's "
                "population), `T` (temperature, °C), `U` (relative humidity, %), `GLO_w_m2` "
                "(global radiation, hourly mean W/m², from the file's J/cm² per hour), `INS` "
                "(sunshine duration, minutes in the hour), `VV` (visibility, m)."
            ),
            "",
            "Dtypes: " + ", ".join(f"`{k}` {v}" for k, v in schema.items()) + ".",
            "",
            "Validation:",
            "",
            *(
                f"- `{k}`: {v}"
                for k, v in results["temperature"].items()
                if k != "department_notes"
            ),
            "",
            (
                "Missing values are Polars nulls: the files leave a field empty where the "
                "station did not measure it. Counts per column are in `null_counts` above."
            ),
            "",
        ]
    if "forecast" in results:
        lines += [
            "## Region-point temperature forecasts",
            "",
            (
                "Source: [Open-Meteo Previous Runs "
                "API](https://open-meteo.com/en/docs/previous-runs-api). Script: "
                "`studies/france_dec_2026_misses/fetch_more.py --part forecast`. Files in "
                f"`{FORECAST_FOLDER}/` have the layout of `weather_day2/`: `time` (UTC), "
                "`temperature_2m_previous_day2` (°C, at the hour) and "
                "`shortwave_radiation_previous_day2` (W/m², the mean over the hour that ends "
                "at `time`, as in `weather_day2/`), each from the run two days before the valid "
                "hour. From 1 November 2025, `weather_day2/` holds the same day-2 radiation for "
                "the three original weather models. Out-of-range values served by Open-Meteo "
                "are kept as served; `implausible_counts` lists them, and the build script "
                "should clip radiation to 0 to 1,400 W/m². The extra weather models also have "
                "`_previous_day1` temperature and radiation here. "
                "From 1 November 2025 the same day-1 columns are in `weather_extra/`, so the "
                "build script should take each column from one folder only. Other columns: "
                "`source` and `region`. A weather model with no data at a point or before its "
                "archive starts gives null columns."
            ),
            "",
            "Validation:",
            "",
            *(f"- `{k}`: {v}" for k, v in results["forecast"].items()),
            "",
        ]
    if "prices" in results:
        price_file = out_dir / "prices" / "day_ahead_fr.parquet"
        schema = pl.read_parquet_schema(price_file)
        lines += [
            "## Day-ahead price",
            "",
            (
                "Source: [Energy-Charts](https://api.energy-charts.info/) price endpoint, "
                f"`bzn=FR`. Licence: {PRICE_LICENCE}. Script: "
                "`studies/france_dec_2026_misses/fetch_more.py --part prices`."
            ),
            "",
            (
                "Columns of `prices/day_ahead_fr.parquet`: `time_utc` (start of the market "
                "interval, from `unix_seconds`, UTC), `price_eur_mwh` (EUR/MWh), "
                "`resolution_minutes` (the gap to the next row: 60 while the market is hourly"
                " and 15 after it moves to 15-minute intervals)."
            ),
            "",
            "Dtypes: " + ", ".join(f"`{k}` {v}" for k, v in schema.items()) + ".",
            "",
            "Validation:",
            "",
            *(f"- `{k}`: {v}" for k, v in results["prices"].items()),
            "",
        ]
    _write_text(text="\n".join(lines), path=out_dir / "README_more.md")
    _write_text(
        text=json.dumps(
            {
                "fetched_at": datetime.now(UTC).isoformat(),
                "history_first_day": HISTORY_FIRST_DAY.isoformat(),
                "history_last_day": HISTORY_LAST_DAY.isoformat(),
                "meteo_france_urls": [MF_PREVIOUS_URL, MF_URL],
                "previous_runs_url": PREVIOUS_RUNS_URL,
                "price_url": ENERGY_CHARTS_PRICE_URL,
                "price_licence": PRICE_LICENCE,
                "results": results,
            },
            indent=2,
            default=str,
        ),
        path=out_dir / "lineage_more.json",
    )


def main() -> None:
    """Run the requested parts, then write the README and the lineage note."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=get_args(PartType), required=True)
    parser.add_argument("--smoke", action="store_true", help="tiny run, written under scratch")
    parser.add_argument(
        "--max-calls",
        type=int,
        default=int(OPEN_METEO_LIMIT_PER_DAY * OPEN_METEO_SAFETY_FACTOR),
        help="cap on the weighted Open-Meteo calls of this run",
    )
    arguments = parser.parse_args()
    out_dir, _ = _paths(smoke=arguments.smoke)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = ("temperature", "prices", "forecast") if arguments.part == "all" else (arguments.part,)
    lineage_path = out_dir / "lineage_more.json"
    results: dict[str, dict[str, object]] = (
        json.loads(lineage_path.read_text())["results"] if lineage_path.exists() else {}
    )
    for part in parts:
        if part == "temperature":
            results[part] = run_temperature(smoke=arguments.smoke)
        elif part == "forecast":
            results[part] = run_forecast(smoke=arguments.smoke, max_calls=arguments.max_calls)
        elif part == "prices":
            results[part] = run_prices(smoke=arguments.smoke)
        else:
            print(json.dumps(run_probe(max_calls=arguments.max_calls), indent=2), flush=True)
            continue
        print(f"{part}: {json.dumps(results[part], indent=2, default=str)[:3000]}", flush=True)
        if lineage_path.exists():
            # Another run may have finished a part since this one started; keep its results.
            results = json.loads(lineage_path.read_text())["results"] | {part: results[part]}
        write_readme_and_lineage(out_dir=out_dir, results=results)


if __name__ == "__main__":
    main()
