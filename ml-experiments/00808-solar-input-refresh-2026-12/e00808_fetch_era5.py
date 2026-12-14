"""Experiment 808: a copy of experiment 791's fetch, extended to November 2026 into its own folder.

The copy fetches 2026-11-01 to 2026-11-30 (overlapping the stored 2026-11-01 to 2026-11-15, so the
builder can compare the overlap) into experiment 808's folder and never writes to experiment 791's.

Original docstring of experiment 791: fetch ERA5 dew point, surface pressure, precipitation, and
10 m wind from Open-Meteo's mirror.

Experiment 791 needs these four fields at the 20 ERA5 cells that surround the six metered solar
farms, from 2019-09-01 to 2026-11-15. The Climate Data Store files in `solar_variables/` end on
2026-07-31, so the second autumn would be missing. Open-Meteo serves the same ERA5 fields in about
a minute per year. The request names the 20 cell centres of `studies.era5_grid` (a public,
coarse box), never a farm's coordinates, with `cell_selection=nearest`, as
`studies/beam_diffuse_split/fetch_era5_open_meteo.py` does for irradiance and temperature.

One parquet is written per year and skipped when it exists, so a crash costs one year. Longwave
radiation is not served by the archive, so experiment 791's network has no longwave input.

    uv run python ml-experiments/00791-*/e00791_fetch_era5.py
"""

import itertools
import json
import logging
import sys
import time
import urllib.request
from pathlib import Path
from typing import Final

import polars as pl
from studies.era5_grid import GRID_LATITUDES, GRID_LONGITUDES
from studies.sources import ML_EXPERIMENTS_DATA_DIR

_LOG: Final[logging.Logger] = logging.getLogger("e00808_fetch_era5")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

SLUG: Final[str] = "00808-solar-input-refresh-2026-12"
OUTPUT_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG / "inputs" / "era5_extra"
ARCHIVE_URL: Final[str] = "https://archive-api.open-meteo.com/v1/archive"
FIRST_DATE: Final[str] = "2026-11-01"
LAST_DATE: Final[str] = "2026-11-30"
VARIABLES: Final[dict[str, str]] = {
    "dew_point_2m": "dew_point_c",
    "surface_pressure": "pressure_hpa",
    "precipitation": "precipitation_mm",
    "wind_speed_10m": "wind_speed_ms",
}
"""Open-Meteo hourly variable to the output column; the wind is requested in m/s."""
REQUEST_TIMEOUT_SECONDS: Final[float] = 300.0
MAX_ATTEMPTS: Final[int] = 5
PAUSE_SECONDS: Final[float] = 20.0
"""Pause between years, so a run stays far below Open-Meteo's free rate limits."""


def fetch_year(*, year: int) -> pl.DataFrame:
    """Return one year of the four fields at every cell, retrying on a network failure.

    Args:
        year: The year to fetch.

    Returns:
        One row per cell and hour, with the cell's latitude and longitude and the four columns.

    Raises:
        RuntimeError: If every attempt failed.
    """
    cells = list(itertools.product(GRID_LATITUDES, GRID_LONGITUDES))
    start = FIRST_DATE if year == int(FIRST_DATE[:4]) else f"{year}-01-01"
    end = LAST_DATE if year == int(LAST_DATE[:4]) else f"{year}-12-31"
    url = (
        f"{ARCHIVE_URL}?latitude={','.join(str(lat) for lat, _ in cells)}"
        f"&longitude={','.join(str(lon) for _, lon in cells)}"
        f"&start_date={start}&end_date={end}&hourly={','.join(VARIABLES)}"
        "&models=era5&timezone=UTC&cell_selection=nearest&wind_speed_unit=ms"
    )
    for attempt in range(MAX_ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                payload = json.loads(response.read())
            break
        except Exception:  # noqa: BLE001 - urllib raises several types for a transient failure
            _LOG.warning("%d attempt %d failed, retrying", year, attempt + 1)
            time.sleep(10.0 * (attempt + 1))
    else:
        msg = f"Open-Meteo failed for {year} after {MAX_ATTEMPTS} attempts"
        raise RuntimeError(msg)
    blocks = payload if isinstance(payload, list) else [payload]
    frames = [
        pl.DataFrame(
            {
                "time": block["hourly"]["time"],
                "latitude": round(block["latitude"], 2),
                "longitude": round(block["longitude"], 2),
                **{column: block["hourly"][name] for name, column in VARIABLES.items()},
            },
            schema_overrides=dict.fromkeys(VARIABLES.values(), pl.Float64),
        )
        for block in blocks
    ]
    return pl.concat(frames).with_columns(
        pl.col("time").str.to_datetime("%Y-%m-%dT%H:%M").dt.replace_time_zone("UTC")
    )


def main() -> int:
    """Fetch every missing year and write one parquet per year."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for year in range(int(FIRST_DATE[:4]), int(LAST_DATE[:4]) + 1):
        path = OUTPUT_DIR / f"era5_extra_{year}.parquet"
        if path.exists():
            _LOG.info("%d already fetched", year)
            continue
        frame = fetch_year(year=year)
        tmp = path.with_suffix(".tmp")
        frame.write_parquet(tmp)
        tmp.rename(path)
        _LOG.info(
            "%d: %d rows, %d cells, nulls %s",
            year,
            frame.height,
            frame.select("latitude", "longitude").n_unique(),
            frame.null_count().row(0),
        )
        time.sleep(PAUSE_SECONDS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
