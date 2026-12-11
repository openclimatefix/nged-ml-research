"""Download the extra weather forecasts and station observations for the France December 2026 study.

Run: `uv run python studies/france_dec_2026_misses/fetch_extra.py`, with
`studies/france_dec_2026_misses` on `PYTHONPATH`.

Six sources, all free and keyless:

- Open-Meteo's Previous Runs API: the day-ahead (`_previous_day1`) forecasts of six more weather
  models at the study's twelve region points, with radiation, temperature, 100 m wind, total cloud
  cover, and visibility where the weather model serves it, plus the two-day-ahead
  (`_previous_day2`) radiation of all nine weather models.
- Météo-France's open hourly station files (Licence Ouverte 2.0), one per département, cut to 15
  November to 10 December 2026.
- Open-Meteo's satellite radiation (LSA SAF and SARAH-3) at every Météo-France station that measures
  radiation, so the satellite products can be checked against the ground.
- Open-Meteo's day-ahead 2 m temperature of all nine weather models, and ECMWF IFS's freshest run,
  at up to 20 temperature stations per region, so the temperature forecasts behind the demand
  forecast can be checked against measured temperature.
- The government's geo API (`geo.api.gouv.fr`): the population and centre of every commune, which
  weight the temperature stations of each region.
- The `api-couleur-tempo.fr` service: EDF's Tempo tariff calendar, one colour (blue, white, or red)
  for each day of four winter seasons.

Every request is cached under the study's `inputs/` folder, so a rerun sends no request for a file
already on disk. The script ends by writing `lineage_extra.json` and a `README_extra.md` that
summarises what each source holds.
"""

import gzip
import io
import json
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

import httpx
import polars as pl
from fetch_data import (
    HISTORICAL_FORECAST_URL,
    INPUTS_DIR,
    MODELS,
    PREVIOUS_RUNS_URL,
    REGIONS,
    SATELLITE_MODELS,
    SATELLITE_URL,
    _get,
    _month_starts,
)

EXTRA_MODELS: Final[tuple[str, ...]] = (
    "icon_d2",
    "meteofrance_arome_france",
    "ecmwf_aifs025_single",
    "gfs_seamless",
    "ukmo_global_deterministic_10km",
    "knmi_harmonie_arome_europe",
)
"""Weather models whose `_previous_day1` radiation Open-Meteo serves over France from November
2025. AROME France's high-resolution variant and the AIFS ensemble are left out, because their
day-ahead radiation is null."""
TEMPO_SEASONS: Final[tuple[str, ...]] = ("2023-2024", "2024-2025", "2025-2026", "2026-2027")
TEMPO_URL: Final[str] = "https://www.api-couleur-tempo.fr/api/joursTempo"
NATIVE_STEP_HOURS: Final[dict[str, int]] = {
    "icon_d2": 1,
    "meteofrance_arome_france": 1,
    "ecmwf_aifs025_single": 6,
    "gfs_seamless": 1,
    "ukmo_global_deterministic_10km": 1,
    "knmi_harmonie_arome_europe": 1,
}
"""Native output step of each extra weather model's radiation at a 24 to 29 hour lead. Open-Meteo
interpolates AIFS's 6-hour means to hourly, so AIFS is scored on daily energy only."""
DAY1_VARIABLES: Final[tuple[str, ...]] = (
    "shortwave_radiation",
    "temperature_2m",
    "wind_speed_100m",
    "cloud_cover",
    "visibility",
)
EXTRA_FIRST_DAY: Final[date] = date(2025, 11, 1)
LAST_DAY: Final[date] = date(2026, 12, 10)

OBS_FIRST_DAY: Final[date] = date(2026, 11, 15)
MF_URL: Final[str] = (
    "https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/HOR/"
    "H_{dept}_latest-2025-2026.csv.gz"
)
MF_DEPARTMENTS: Final[tuple[str, ...]] = tuple(f"{n:02d}" for n in range(1, 96) if n != 20)
"""Mainland départements. Corsica is in no study region, and its files are named differently."""
MF_COLUMNS: Final[tuple[str, ...]] = (
    "NUM_POSTE",
    "NOM_USUEL",
    "LAT",
    "LON",
    "ALTI",
    "AAAAMMJJHH",
    "GLO",
    "QGLO",
    "INS",
    "VV",
    "WW",
    "N",
    "NBAS",
    "T",
    "TD",
    "U",
)
"""Station number and name, position, the hour (UTC, labelling the hour that ends there), global
radiation `GLO` (J/cm² in the hour) and its quality code, sunshine duration `INS` (minutes in the
hour), visibility `VV` (m), present weather `WW` (a code), total and low cloud amount `N` and `NBAS`
(octas), temperature `T` and dew point `TD` (°C), and relative humidity `U` (%)."""
GLO_J_PER_CM2_TO_W_PER_M2: Final[float] = 10_000 / 3_600
"""`GLO` is J/cm² in the hour ending at the label; ×10,000/3,600 gives the hour's mean in W/m²."""
STATION_BATCH: Final[int] = 50
DEPARTMENT_REGION: Final[dict[str, str]] = {
    **dict.fromkeys(("75", "77", "78", "91", "92", "93", "94", "95"), "11"),
    **dict.fromkeys(("18", "28", "36", "37", "41", "45"), "24"),
    **dict.fromkeys(("21", "25", "39", "58", "70", "71", "89", "90"), "27"),
    **dict.fromkeys(("14", "27", "50", "61", "76"), "28"),
    **dict.fromkeys(("02", "59", "60", "62", "80"), "32"),
    **dict.fromkeys(("08", "10", "51", "52", "54", "55", "57", "67", "68", "88"), "44"),
    **dict.fromkeys(("44", "49", "53", "72", "85"), "52"),
    **dict.fromkeys(("22", "29", "35", "56"), "53"),
    **dict.fromkeys(("16", "17", "19", "23", "24", "33", "40", "47", "64", "79", "86", "87"), "75"),
    **dict.fromkeys(
        ("09", "11", "12", "30", "31", "32", "34", "46", "48", "65", "66", "81", "82"), "76"
    ),
    **dict.fromkeys(("01", "03", "07", "15", "26", "38", "42", "43", "63", "69", "73", "74"), "84"),
    **dict.fromkeys(("04", "05", "06", "13", "83", "84"), "93"),
}
"""The INSEE region of each mainland département. Corsica (2A, 2B) is in no study region."""
TEMPERATURE_STATIONS_PER_REGION: Final[int] = 20
"""Stations per region whose temperature is compared with each weather model's day-ahead forecast.
They are the stations below 800 m with a complete record that stand nearest to the most people, and
each carries the share of its region's population nearer to it than to any other kept station."""
TEMPERATURE_CHECK_DAYS: Final[tuple[date, date]] = (date(2026, 11, 15), date(2026, 12, 9))
TEMPERATURE_WINDOW_HOURS: Final[int] = 25 * 24
"""Hours from 15 November to 9 December inclusive."""
COMMUNES_URL: Final[str] = "https://geo.api.gouv.fr/communes"
MAX_STATION_ALTITUDE_M: Final[float] = 800.0
"""Stations above this altitude are left out: few people heat homes there, and Open-Meteo's fixed
lapse-rate correction is furthest from the truth there under a winter inversion."""


def _write_parquet(*, frame: pl.DataFrame, path: Path) -> None:
    """Write `frame` to `path` through a temporary file, so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.write_parquet(tmp)
    tmp.replace(path)


def _write_text(*, text: str, path: Path) -> None:
    """Write `text` to `path` through a temporary file."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def _get_open_meteo(
    *, client: httpx.Client, url: str, params: dict[str, str | int | float]
) -> dict | list | None:
    """Send one Open-Meteo request, or return None where the weather model has no data there.

    Open-Meteo answers HTTP 400 "No data is available for this location" for a point outside a
    regional weather model's domain, such as ICON-D2 in western Bretagne. When the free tier's
    hourly limit is reached, `_get` gives up after its retries, and this waits an hour and tries
    again, up to three times.
    """
    for _ in range(3):
        try:
            return _get(client=client, url=url, params=params).json()
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 400 and "No data is available" in error.response.text:
                return None
            raise
        except RuntimeError:
            print("Open-Meteo limit reached; waiting an hour", flush=True)
            time.sleep(3_600)
    raise RuntimeError(f"Open-Meteo still refusing {url} after three hours")


def _quarter_ranges(*, first: date, last: date) -> list[tuple[date, date]]:
    """Return the first and last day of each calendar quarter-sized block from `first` to `last`."""
    months = _month_starts(first=first, last=last)
    ranges: list[tuple[date, date]] = []
    for i in range(0, len(months), 3):
        block = months[i : i + 3]
        end = (block[-1].replace(day=28) + timedelta(days=4)).replace(day=1) - timedelta(days=1)
        ranges.append((max(block[0], first), min(end, last)))
    return ranges


def fetch_model_chunk(
    *,
    client: httpx.Client,
    model: str,
    region: str,
    first: date,
    last: date,
    variables: tuple[tuple[str, str], ...],
    folder: str,
) -> Path:
    """Fetch one weather model's earlier-run forecasts at one region point over one date range.

    Each entry of `variables` is a variable name and the Previous Runs suffix to read it at, such as
    `("shortwave_radiation", "_previous_day1")`. The column is named variable plus suffix.
    """
    path = INPUTS_DIR / folder / f"{model}_{region}_{first:%Y-%m-%d}_{last:%Y-%m-%d}.parquet"
    if path.exists():
        return path
    _, latitude, longitude = REGIONS[region]
    names = [f"{name}{suffix}" for name, suffix in variables]
    params: dict[str, str | int | float] = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": f"{first:%Y-%m-%d}",
        "end_date": f"{last:%Y-%m-%d}",
        "timezone": "GMT",
        "wind_speed_unit": "ms",
        "models": model,
        "hourly": ",".join(names),
    }
    response = _get_open_meteo(client=client, url=PREVIOUS_RUNS_URL, params=params)
    if response is None:
        hours = pl.datetime_range(
            datetime(first.year, first.month, first.day),  # noqa: DTZ001 UTC
            datetime(last.year, last.month, last.day, 23),  # noqa: DTZ001 UTC
            interval="1h",
            eager=True,
        )
        payload = {"time": hours.dt.strftime("%Y-%m-%dT%H:%M").to_list()}
    else:
        payload = response["hourly"]  # ty: ignore[invalid-argument-type]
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


def fetch_meteo_france(*, client: httpx.Client, dept: str) -> Path:
    """Fetch one département's hourly station file and keep the columns and days the study reads."""
    path = INPUTS_DIR / "meteo_france_hourly" / f"H_{dept}.parquet"
    if path.exists():
        return path
    response = _get(client=client, url=MF_URL.format(dept=dept), params={})
    text = gzip.decompress(response.content).decode("utf-8")
    first = datetime(OBS_FIRST_DAY.year, OBS_FIRST_DAY.month, OBS_FIRST_DAY.day)  # noqa: DTZ001 UTC
    frame = (
        pl.read_csv(
            io.StringIO(text), separator=";", infer_schema_length=0, columns=list(MF_COLUMNS)
        )
        .with_columns(time=(pl.col("AAAAMMJJHH") + "00").str.to_datetime("%Y%m%d%H%M"))
        .filter(pl.col("time") >= first)
        .with_columns(
            pl.col("LAT", "LON", "ALTI", "GLO", "INS", "VV", "N", "NBAS", "T", "TD", "U").cast(
                pl.Float64, strict=False
            ),
            pl.col("WW", "QGLO").cast(pl.Int32, strict=False),
            dept=pl.lit(dept),
        )
        .with_columns(glo_w_m2=pl.col("GLO") * GLO_J_PER_CM2_TO_W_PER_M2)
        .drop("AAAAMMJJHH")
    )
    _write_parquet(frame=frame, path=path)
    return path


def fetch_satellite_at_stations(*, client: httpx.Client, source: str) -> Path:
    """Fetch one satellite radiation product at each Météo-France station measuring radiation."""
    path = INPUTS_DIR / "satellite_at_stations" / f"{source}.parquet"
    if path.exists():
        return path
    stations = (
        pl.scan_parquet(INPUTS_DIR / "meteo_france_hourly" / "H_*.parquet")
        .filter(pl.col("GLO").is_not_null())
        .group_by("NUM_POSTE")
        .agg(pl.col("LAT").first(), pl.col("LON").first())
        .sort("NUM_POSTE")
        .collect()
    )
    frames: list[pl.DataFrame] = []
    for start in range(0, stations.height, STATION_BATCH):
        batch = stations.slice(start, STATION_BATCH)
        payload = _get_open_meteo(
            client=client,
            url=SATELLITE_URL,
            params={
                "latitude": ",".join(f"{v:.4f}" for v in batch["LAT"]),
                "longitude": ",".join(f"{v:.4f}" for v in batch["LON"]),
                "start_date": f"{OBS_FIRST_DAY:%Y-%m-%d}",
                "end_date": f"{LAST_DAY:%Y-%m-%d}",
                "timezone": "GMT",
                "models": SATELLITE_MODELS[source],
                "hourly": "shortwave_radiation",
            },
        )
        if payload is None:
            raise RuntimeError(f"No satellite {source} data at stations {start} onward")
        items = payload if isinstance(payload, list) else [payload]
        frames.extend(
            pl.DataFrame(
                {
                    "time": pl.Series(item["hourly"]["time"]).str.to_datetime("%Y-%m-%dT%H:%M"),
                    "shortwave_radiation": pl.Series(
                        item["hourly"]["shortwave_radiation"], dtype=pl.Float64
                    ),
                }
            ).with_columns(NUM_POSTE=pl.lit(station), source=pl.lit(source))
            for station, item in zip(batch["NUM_POSTE"], items, strict=True)
        )
    _write_parquet(frame=pl.concat(frames), path=path)
    return path


def fetch_communes(*, client: httpx.Client) -> Path:
    """Fetch every French commune's population, centre, and region from the government's geo API."""
    path = INPUTS_DIR / "communes.parquet"
    if path.exists():
        return path
    payload = _get(
        client=client,
        url=COMMUNES_URL,
        params={
            "fields": "code,population,centre,codeRegion",
            "format": "json",
            "geometry": "centre",
        },
    ).json()
    frame = pl.DataFrame(
        [
            {
                "commune": commune["code"],
                "region": commune["codeRegion"],
                "population": commune["population"],
                "lon": commune["centre"]["coordinates"][0],
                "lat": commune["centre"]["coordinates"][1],
            }
            for commune in payload
            if commune.get("population")
            and commune.get("centre")
            and commune.get("codeRegion") in REGIONS
        ]
    )
    _write_parquet(frame=frame, path=path)
    return path


def fetch_tempo_calendar(*, client: httpx.Client) -> Path:
    """Fetch EDF's Tempo tariff colour of every day, one request per winter season.

    Args:
        client: The HTTP client to send the requests with.

    Returns:
        The path of the cached JSON file, which holds one record per day. The request is skipped
        where the file already exists.
    """
    path = INPUTS_DIR / "tempo_calendar.json"
    if path.exists():
        return path
    rows = []
    for season in TEMPO_SEASONS:
        response = client.get(TEMPO_URL, params={"periode": season}, timeout=60.0)
        response.raise_for_status()
        rows.extend(response.json())
    _write_text(text=json.dumps(rows), path=path)
    return path


def _station_population(*, communes: pl.DataFrame, stations: pl.DataFrame) -> pl.DataFrame:
    """Sum the population of the communes nearer to each station than to any other in its region."""
    return (
        communes.join(stations.select("NUM_POSTE", "region", "LAT", "LON"), on="region")
        .with_columns(
            distance2=(pl.col("lat") - pl.col("LAT")) ** 2
            + ((pl.col("lon") - pl.col("LON")) * pl.col("lat").radians().cos()) ** 2
        )
        .filter(pl.col("distance2") == pl.col("distance2").min().over("commune"))
        .unique(subset="commune", keep="first")
        .group_by("NUM_POSTE")
        .agg(pl.col("population").sum())
    )


def temperature_stations() -> Path:
    """Choose the temperature stations and their population weights, and save them."""
    path = INPUTS_DIR / "temperature_stations.parquet"
    if path.exists():
        return path
    window = (pl.col("time") >= datetime(2026, 11, 15)) & (pl.col("time") < datetime(2026, 12, 10))  # noqa: DTZ001 UTC
    event = (pl.col("time") >= datetime(2026, 12, 6)) & (pl.col("time") < datetime(2026, 12, 9))  # noqa: DTZ001 UTC
    candidates = (
        pl.scan_parquet(INPUTS_DIR / "meteo_france_hourly" / "H_*.parquet")
        .with_columns(region=pl.col("dept").replace_strict(DEPARTMENT_REGION, default=None))
        .filter(pl.col("region").is_not_null())
        .group_by("NUM_POSTE", "region")
        .agg(
            pl.col("NOM_USUEL", "LAT", "LON", "ALTI").first(),
            pl.col("T").filter(event).is_not_null().sum().alias("t_event_hours"),
            pl.col("T").filter(window).is_not_null().sum().alias("t_window_hours"),
        )
        .filter(
            pl.col("t_event_hours") >= 70,
            pl.col("t_window_hours") >= 0.9 * TEMPERATURE_WINDOW_HOURS,
            pl.col("ALTI") <= MAX_STATION_ALTITUDE_M,
        )
        .collect()
    )
    communes = pl.read_parquet(INPUTS_DIR / "communes.parquet")
    kept = (
        candidates.join(
            _station_population(communes=communes, stations=candidates), on="NUM_POSTE", how="left"
        )
        .with_columns(pl.col("population").fill_null(0))
        .sort("region", "population", "NUM_POSTE", descending=[False, True, False])
        .group_by("region", maintain_order=True)
        .head(TEMPERATURE_STATIONS_PER_REGION)
        .drop("population")
    )
    frame = (
        kept.join(_station_population(communes=communes, stations=kept), on="NUM_POSTE", how="left")
        .with_columns(pl.col("population").fill_null(0))
        .with_columns(weight=pl.col("population") / pl.col("population").sum().over("region"))
        .sort("region", "NUM_POSTE")
    )
    _write_parquet(frame=frame, path=path)
    return path


def fetch_temperature_at_stations(*, client: httpx.Client, source: str) -> Path:
    """Fetch one weather model's day-ahead 2 m temperature, or the IFS freshest run, at stations.

    `source` is a weather model's Open-Meteo name, read at `_previous_day1`, or `analysis`, which is
    ECMWF IFS's freshest run from the historical-forecast archive. Each station's altitude is sent,
    so Open-Meteo corrects the grid cell's temperature to the station's height (at a fixed
    6.5 K/km).
    A station outside a regional weather model's domain is left out of that weather model's file.
    """
    path = INPUTS_DIR / "temperature_at_stations" / f"{source}.parquet"
    if path.exists():
        return path
    stations = pl.read_parquet(temperature_stations())
    name = "temperature_2m" if source == "analysis" else "temperature_2m_previous_day1"
    url = HISTORICAL_FORECAST_URL if source == "analysis" else PREVIOUS_RUNS_URL

    def request(batch: pl.DataFrame) -> list[dict] | None:
        payload = _get_open_meteo(
            client=client,
            url=url,
            params={
                "latitude": ",".join(f"{v:.4f}" for v in batch["LAT"]),
                "longitude": ",".join(f"{v:.4f}" for v in batch["LON"]),
                "elevation": ",".join(f"{v:.0f}" for v in batch["ALTI"]),
                "start_date": f"{TEMPERATURE_CHECK_DAYS[0]:%Y-%m-%d}",
                "end_date": f"{TEMPERATURE_CHECK_DAYS[1]:%Y-%m-%d}",
                "timezone": "GMT",
                "models": "ecmwf_ifs025" if source == "analysis" else source,
                "hourly": name,
            },
        )
        if payload is None:
            return None
        return payload if isinstance(payload, list) else [payload]

    frames: list[pl.DataFrame] = []
    for start in range(0, stations.height, STATION_BATCH):
        batch = stations.slice(start, STATION_BATCH)
        items = request(batch) or [
            (request(batch.slice(i, 1)) or [None])[0] for i in range(batch.height)
        ]
        for row, item in zip(batch.iter_rows(named=True), items, strict=True):
            if item is None:
                continue
            frames.append(
                pl.DataFrame(
                    {
                        "time": pl.Series(item["hourly"]["time"]).str.to_datetime("%Y-%m-%dT%H:%M"),
                        "temperature_2m": pl.Series(item["hourly"][name], dtype=pl.Float64),
                    }
                ).with_columns(
                    NUM_POSTE=pl.lit(row["NUM_POSTE"]),
                    region=pl.lit(row["region"]),
                    source=pl.lit(source),
                    grid_latitude=pl.lit(item["latitude"]),
                    grid_longitude=pl.lit(item["longitude"]),
                    elevation_used_m=pl.lit(item["elevation"]),
                )
            )
    _write_parquet(frame=pl.concat(frames), path=path)
    return path


def write_readme() -> None:
    """Summarise what each fetched source holds, from the files themselves."""
    lines = ["# Extra inputs for the France December 2026 study", ""]
    for folder, label in (
        ("weather_extra", "Open-Meteo day-ahead forecasts, extra weather models"),
        ("weather_day2", "Open-Meteo two-day-ahead radiation, all weather models"),
        ("meteo_france_hourly", "Météo-France hourly stations"),
        ("satellite_at_stations", "Satellite radiation at the stations"),
        ("temperature_at_stations", "Day-ahead 2 m temperature forecasts at the stations"),
    ):
        files = sorted((INPUTS_DIR / folder).glob("*.parquet"))
        if not files:
            lines += [f"## {label}", "", "No files.", ""]
            continue
        frame = pl.read_parquet(files)
        lines += [
            f"## {label}",
            "",
            (
                f"{len(files)} files, {frame.height} rows, "
                f"{frame['time'].min()} to {frame['time'].max()} (UTC)."
            ),
            "",
        ]
        nulls = frame.select(pl.all().null_count()).row(0, named=True)
        lines += [
            "Null count per column: " + ", ".join(f"`{k}` {v}" for k, v in nulls.items()) + ".",
            "",
        ]
        if folder == "meteo_france_hourly":
            counts = frame.group_by("NUM_POSTE").agg(
                pl.col("GLO").is_not_null().any().alias("glo"),
                pl.col("VV").is_not_null().any().alias("vv"),
                pl.col("WW").is_not_null().any().alias("ww"),
            )
            lines += [
                (
                    f"{counts.height} stations; {counts['glo'].sum()} report radiation,"
                    f" {counts['vv'].sum()} visibility, and {counts['ww'].sum()} present weather."
                ),
                "",
            ]
    _write_text(text="\n".join(lines), path=INPUTS_DIR / "README_extra.md")


def main() -> None:
    """Download every source, then write the lineage note and the README."""
    with httpx.Client() as client:
        for dept in MF_DEPARTMENTS:
            fetch_meteo_france(client=client, dept=dept)
        print("Météo-France done", flush=True)
        for source in SATELLITE_MODELS:
            fetch_satellite_at_stations(client=client, source=source)
        print("satellite at stations done", flush=True)
        fetch_communes(client=client)
        fetch_tempo_calendar(client=client)
        for source in ("analysis", *MODELS, *EXTRA_MODELS):
            fetch_temperature_at_stations(client=client, source=source)
        print("temperature at stations done", flush=True)
        day1 = (
            *((name, "_previous_day1") for name in DAY1_VARIABLES),
            ("shortwave_radiation", "_previous_day2"),
        )
        for first, last in _quarter_ranges(first=EXTRA_FIRST_DAY, last=LAST_DAY):
            for model in EXTRA_MODELS:
                for region in REGIONS:
                    fetch_model_chunk(
                        client=client,
                        model=model,
                        region=region,
                        first=first,
                        last=last,
                        variables=day1,
                        folder="weather_extra",
                    )
            for model in MODELS:
                for region in REGIONS:
                    fetch_model_chunk(
                        client=client,
                        model=model,
                        region=region,
                        first=first,
                        last=last,
                        variables=(("shortwave_radiation", "_previous_day2"),),
                        folder="weather_day2",
                    )
            print(f"Open-Meteo {first} to {last} done", flush=True)

    _write_text(
        path=INPUTS_DIR / "lineage_extra.json",
        text=json.dumps(
            {
                "fetched_at": datetime.now(UTC).isoformat(),
                "extra_models": list(EXTRA_MODELS),
                "native_step_hours": NATIVE_STEP_HOURS,
                "extra_first_day": EXTRA_FIRST_DAY.isoformat(),
                "meteo_france_url": MF_URL,
                "observations_first_day": OBS_FIRST_DAY.isoformat(),
                "last_day": LAST_DAY.isoformat(),
            },
            indent=2,
        ),
    )
    write_readme()


if __name__ == "__main__":
    main()
