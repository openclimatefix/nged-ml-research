"""Download CAMS satellite-derived irradiance at the 12 region points, 25 November to 9 December 2026.

Run: `uv run --with cdsapi python studies/france_dec_2026_misses/fetch_cams.py`.

The CAMS solar radiation time series (Atmosphere Data Store dataset `cams-solar-radiation-timeseries`)
is a satellite retrieval that is independent of the weather models. The study uses it as a third
satellite check on the fog, next to the LSA SAF and SARAH-3 retrievals. The request is at a
15-minute step, and the service publishes irradiation in Wh/m² per step, so the mean flux in W/m² is
four times the value. Each hour is the mean of its four steps, labelled by the hour's end (the same
convention as the weather forecasts' radiation). A point whose request fails is reported and
skipped, so the page says which points CAMS covers.
"""

import csv
import io
from pathlib import Path
from typing import Final

import polars as pl
from fetch_data import INPUTS_DIR, REGIONS

ADS_URL: Final[str] = "https://ads.atmosphere.copernicus.eu/api"
DATASET: Final[str] = "cams-solar-radiation-timeseries"
FIRST_DATE: Final[str] = "2026-11-25"
LAST_DATE: Final[str] = "2026-12-09"
RAW_DIR: Final[Path] = INPUTS_DIR / "cams"
FLUX_PER_STEP: Final[int] = 4
"""Wh/m² in a 15-minute step times four is the mean flux in W/m²."""


def _api_key() -> str:
    """Read the Copernicus key from `~/.cdsapirc`."""
    for line in Path.home().joinpath(".cdsapirc").read_text().splitlines():
        if line.startswith("key:"):
            return line.split(":", 1)[1].strip()
    raise RuntimeError("no key found in ~/.cdsapirc")


def fetch_point(*, region: str) -> Path:
    """Download one region's CSV unless it exists already."""
    import cdsapi  # ty: ignore[import-not-found]

    destination = RAW_DIR / f"cams_{region}_{FIRST_DATE}_{LAST_DATE}.csv"
    if destination.exists():
        return destination
    _, latitude, longitude = REGIONS[region]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(".partial")
    client = cdsapi.Client(url=ADS_URL, key=_api_key(), quiet=True)
    client.retrieve(
        DATASET,
        {
            "sky_type": "observed_cloud",
            "location": {"latitude": latitude, "longitude": longitude},
            "altitude": "-999.",
            "date": [f"{FIRST_DATE}/{LAST_DATE}"],
            "time_step": "15minute",
            "time_reference": "universal_time",
            "data_format": "csv",
        },
        str(partial),
    )
    partial.rename(destination)
    return destination


def tidy(*, path: Path, region: str) -> pl.DataFrame:
    """Return the hourly mean global horizontal irradiance of one CSV, labelled by the hour's end."""
    rows = [
        line
        for line in csv.reader(io.StringIO(path.read_text()), delimiter=";")
        if line and not line[0].startswith("#")
    ]
    frame = pl.DataFrame(rows, schema=[f"c{i}" for i in range(len(rows[0]))], orient="row")
    return (
        frame.select(
            pl.col("c0")
            .str.split("/")
            .list.get(1)
            .str.to_datetime("%Y-%m-%dT%H:%M:%S%.f")
            .alias("end"),
            (pl.col("c6").cast(pl.Float64) * FLUX_PER_STEP).alias("ghi_w_m2"),
        )
        .with_columns(
            time=(pl.col("end") - pl.duration(minutes=1)).dt.truncate("1h") + pl.duration(hours=1)
        )
        .group_by("time")
        .agg(pl.col("ghi_w_m2").mean(), pl.len().alias("n_steps"))
        .filter(pl.col("n_steps") == FLUX_PER_STEP)
        .with_columns(region=pl.lit(region))
        .select("region", "time", "ghi_w_m2")
        .sort("time")
    )


def main() -> None:
    """Download each point, tidy the CSVs, and write `cams_hourly.parquet`."""
    frames = []
    for region in REGIONS:
        try:
            path = fetch_point(region=region)
        except Exception as error:  # noqa: BLE001
            print("skipped", region, error, flush=True)
            continue
        frames.append(tidy(path=path, region=region))
        print("done", region, flush=True)
    if frames:
        pl.concat(frames).write_parquet(INPUTS_DIR / "cams_hourly.parquet")


if __name__ == "__main__":
    main()
