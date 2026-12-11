"""Download the public data behind the study of France's wind and solar misses of 7-8 Dec 2026.

Run: `uv run python studies/france_dec_2026_misses/fetch_data.py`.

Four sources, all free and keyless:

- RTE's eCO2mix regional series (ODRE open-data portal): half-hourly demand, wind, and solar for
  each mainland region, the consolidated archive up to 31 August 2026 and the real-time series
  after it.
- RTE's eCO2mix national series: quarter-hourly demand, RTE's own day-ahead and same-day demand
  forecasts (`prevision_j1`, `prevision_j`), wind, and solar.
- Open-Meteo's satellite radiation and IFS-analysis archives: the weather that actually occurred, at
  one point per region.
- Open-Meteo's Previous Runs API: each weather model's forecast made one day before the valid hour
  (`_previous_day1`), at the same points.

Every request is cached under the study's `inputs/` folder, so a rerun sends no request for a chunk
already on disk, and a crash loses at most the chunk in flight.
"""

import io
import json
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

import httpx
import polars as pl
from studies.sources import INPUTS_FOLDER, WEATHER_FOLDER, study_dir_for

STUDY_DIR: Final[Path] = study_dir_for(study="france_dec_2026_misses")
INPUTS_DIR: Final[Path] = STUDY_DIR / INPUTS_FOLDER

FIRST_DAY: Final[date] = date(2024, 1, 25)
"""Open-Meteo's `_previous_day1` forecasts of the ICON models start on 19 January 2024, and the
ECMWF and ARPEGE ones on or before this date."""
LAST_DAY: Final[date] = date(2026, 12, 10)

ODRE: Final[str] = "https://odre.opendatasoft.com/api/explore/v2.1/catalog/datasets"
PREVIOUS_RUNS_URL: Final[str] = "https://previous-runs-api.open-meteo.com/v1/forecast"
SATELLITE_URL: Final[str] = "https://satellite-api.open-meteo.com/v1/archive"
HISTORICAL_FORECAST_URL: Final[str] = "https://historical-forecast-api.open-meteo.com/v1/forecast"
OBSERVED_SOURCES: Final[tuple[str, ...]] = ("satellite_lsa_saf", "satellite_sarah3", "analysis")
SATELLITE_MODELS: Final[dict[str, str]] = {
    "satellite_lsa_saf": "eumetsat_lsa_saf_msg",
    "satellite_sarah3": "eumetsat_sarah3",
}
"""`satellite_lsa_saf` is shortwave radiation derived from EUMETSAT's Land Surface Analysis SAF
retrieval, and `satellite_sarah3` is the CM SAF SARAH-3 retrieval, both served by Open-Meteo's
satellite archive. Each model is requested by name, because the archive's default blends in a
forecast model. They are the closest free record of the sunshine that reached the ground.
`analysis` is the ECMWF IFS values that Open-Meteo's historical-forecast archive serves, which for
each hour are the freshest run, so they are close to an analysis. ERA5 is not used, because it ends
about five days before the present."""

REGIONS: Final[dict[str, tuple[str, float, float]]] = {
    "11": ("Île-de-France", 48.7, 2.5),
    "24": ("Centre-Val de Loire", 47.5, 1.7),
    "27": ("Bourgogne-Franche-Comté", 47.2, 5.0),
    "28": ("Normandie", 49.1, 0.2),
    "32": ("Hauts-de-France", 49.9, 2.8),
    "44": ("Grand Est", 48.7, 5.5),
    "52": ("Pays de la Loire", 47.5, -0.8),
    "53": ("Bretagne", 48.1, -2.8),
    "75": ("Nouvelle-Aquitaine", 45.1, 0.3),
    "76": ("Occitanie", 43.8, 2.2),
    "84": ("Auvergne-Rhône-Alpes", 45.4, 4.6),
    "93": ("Provence-Alpes-Côte d'Azur", 43.9, 6.0),
}
"""Mainland regions with an approximate point in the middle of each (INSEE code, name, latitude,
longitude). One point per region is coarse, and the page lists that as a limitation."""

MODELS: Final[tuple[str, ...]] = ("ecmwf_ifs025", "icon_eu", "meteofrance_arpege_europe")
WEATHER_VARIABLES: Final[tuple[str, ...]] = (
    "shortwave_radiation",
    "cloud_cover",
    "cloud_cover_low",
    "wind_speed_100m",
    "temperature_2m",
)
HTTP_TIMEOUT_S: Final[float] = 120.0
HTTP_RETRIES: Final[int] = 6


def _get(
    *,
    client: httpx.Client,
    url: str,
    params: dict[str, str | int | float] | list[tuple[str, str | int]],
) -> httpx.Response:
    """Send one GET, retrying with a growing pause on a 429 or a network error."""
    for attempt in range(HTTP_RETRIES):
        try:
            response = client.get(url, params=params, timeout=HTTP_TIMEOUT_S)  # ty: ignore[invalid-argument-type]
        except httpx.TransportError:
            time.sleep(5 * (attempt + 1))
            continue
        if response.status_code in (429, 500, 502, 503):
            time.sleep(20 * (attempt + 1))
            continue
        response.raise_for_status()
        return response
    raise RuntimeError(f"Gave up on {url} {params}")


def _month_starts(*, first: date, last: date) -> list[date]:
    """Return the first day of every calendar month from `first`'s month to `last`'s."""
    months: list[date] = []
    cursor = first.replace(day=1)
    while cursor <= last:
        months.append(cursor)
        cursor = (cursor.replace(day=28) + timedelta(days=4)).replace(day=1)
    return months


def fetch_odre_month(*, client: httpx.Client, dataset: str, month: date, level: str) -> Path:
    """Fetch one month of an ODRE dataset with the CSV export, unless the file exists already.

    The export endpoint has no page limit, so one request holds every region of the month.
    """
    path = INPUTS_DIR / "eco2mix" / f"{dataset}_{level}_{month:%Y-%m}.parquet"
    if path.exists():
        return path
    next_month = (month.replace(day=28) + timedelta(days=4)).replace(day=1)
    where = (
        f"date_heure>=date'{month:%Y-%m-%d}T00:00:00Z' AND "
        f"date_heure<date'{next_month:%Y-%m-%d}T00:00:00Z'"
    )
    select = (
        "date_heure,consommation,eolien,solaire,prevision_j1,prevision_j"
        if level == "national"
        else "date_heure,code_insee_region,consommation,eolien,solaire"
    )
    response = _get(
        client=client,
        url=f"{ODRE}/{dataset}/exports/csv",
        params={
            "where": where,
            "select": select,
            "order_by": "date_heure",
            "delimiter": ",",
            "timezone": "UTC",
        },
    )
    text = response.text
    frame = (
        pl.read_csv(io.StringIO(text), infer_schema_length=0) if text.strip() else pl.DataFrame()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.write_parquet(tmp)
    tmp.replace(path)
    return path


def fetch_weather_chunk(
    *, client: httpx.Client, source: str, region: str, first: date, last: date
) -> Path:
    """Fetch the weather of one region over one date range, from the ERA5 archive or one model."""
    path = (
        INPUTS_DIR / WEATHER_FOLDER / f"{source}_{region}_{first:%Y-%m-%d}_{last:%Y-%m-%d}.parquet"
    )
    if path.exists():
        return path
    _, latitude, longitude = REGIONS[region]
    params: dict[str, str | int | float] = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": f"{first:%Y-%m-%d}",
        "end_date": f"{last:%Y-%m-%d}",
        "timezone": "GMT",
        "wind_speed_unit": "ms",
    }
    if source in SATELLITE_MODELS:
        url = SATELLITE_URL
        params["models"] = SATELLITE_MODELS[source]
        params["hourly"] = "shortwave_radiation"
        suffix = ""
    elif source == "analysis":
        url = HISTORICAL_FORECAST_URL
        params["models"] = "ecmwf_ifs025"
        params["hourly"] = ",".join(WEATHER_VARIABLES)
        suffix = ""
    else:
        url = PREVIOUS_RUNS_URL
        params["models"] = source
        params["hourly"] = ",".join(f"{name}_previous_day1" for name in WEATHER_VARIABLES)
        suffix = "_previous_day1"
    payload = _get(client=client, url=url, params=params).json()["hourly"]
    frame = pl.DataFrame(
        {
            "time": pl.Series(payload["time"]).str.to_datetime("%Y-%m-%dT%H:%M"),
            **{
                name: pl.Series(payload[f"{name}{suffix}"], dtype=pl.Float64)
                if f"{name}{suffix}" in payload
                else pl.Series([None] * len(payload["time"]), dtype=pl.Float64)
                for name in WEATHER_VARIABLES
            },
        }
    ).with_columns(source=pl.lit(source), region=pl.lit(region))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.write_parquet(tmp)
    tmp.replace(path)
    return path


def main() -> None:
    """Download every source, then write a lineage note."""
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    months = _month_starts(first=FIRST_DAY, last=LAST_DAY)
    with httpx.Client() as client:
        for month in months:
            for dataset_national, dataset_regional in (
                ("eco2mix-national-cons-def", "eco2mix-regional-cons-def"),
                ("eco2mix-national-tr", "eco2mix-regional-tr"),
            ):
                # Each archive holds only its own months, so an empty month file is expected.
                fetch_odre_month(
                    client=client, dataset=dataset_national, month=month, level="national"
                )
                fetch_odre_month(
                    client=client, dataset=dataset_regional, month=month, level="regional"
                )
            print(f"eco2mix {month:%Y-%m} done", flush=True)
        quarters = [months[i : i + 3] for i in range(0, len(months), 3)]
        for region in REGIONS:
            for quarter in quarters:
                first = max(quarter[0], FIRST_DAY)
                end_month = quarter[-1]
                last = min(
                    (end_month.replace(day=28) + timedelta(days=4)).replace(day=1)
                    - timedelta(days=1),
                    LAST_DAY,
                )
                for source in (*OBSERVED_SOURCES, *MODELS):
                    fetch_weather_chunk(
                        client=client, source=source, region=region, first=first, last=last
                    )
            print(f"weather region {region} done", flush=True)
    (STUDY_DIR / "lineage.json").write_text(
        json.dumps(
            {
                "fetched_at": datetime.now(UTC).isoformat(),
                "first_day": FIRST_DAY.isoformat(),
                "last_day": LAST_DAY.isoformat(),
                "models": list(MODELS),
                "regions": {code: name for code, (name, _, _) in REGIONS.items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
