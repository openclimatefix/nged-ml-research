"""Experiment 764: paths, constants, and the region and pixel tables shared by every script.

The two grid supply points (GSPs) are series 28 (Bicker Fen 132kV, NESO region `BICF_1`) and series
27 (Walpole 132kV, NESO region `WALP_B`). Satellite sunshine comes from SARAH-3 on its 0.05-degree
grid; `e00764_pixels.py` cuts the pixels of each region out of the daily files.
"""

import json
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from shapely.geometry import Point, shape
from studies.sources import ML_EXPERIMENTS_DATA_DIR, REPO_DATA_DIR

NAME: Final[str] = "00764-gsp-area-irradiance-map-data-look"
DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / NAME
"""The experiment's private data folder."""
SARAH_SIS_DIR: Final[Path] = REPO_DATA_DIR / "studies/downloads/observations/SARAH-3/SIS"
E740_OBSERVED: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR
    / "00740-gsp-retrain-after-series-28-sign-repair/arm_R/inputs/observed.parquet"
)
"""Experiment 740's cleaned GSP power in MW, series 28's sign repaired (negative is export)."""
E749_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00749-gsp-weather-over-the-served-area"
PVLIVE: Final[Path] = E749_DIR / "pvlive" / "pvlive_gsp.parquet"
REGIONS_GEOJSON_GLOB: Final[str] = "neso/unzipped/Proj_4326/*.geojson"
METADATA: Final[Path] = REPO_DATA_DIR / "NGED" / "metadata.parquet"

REGION_OF_SERIES: Final[dict[int, str]] = {28: "BICF_1", 27: "WALP_B"}
PVLIVE_GSP_OF_SERIES: Final[dict[int, int]] = {28: 24, 27: 298}
CAPACITY_MW: Final[dict[int, float]] = {28: 170.9, 27: 384.3}
"""Effective capacity per series, MW (experiment 740)."""
SERIES: Final[tuple[int, ...]] = (28, 27)

SARAH_FILL: Final[int] = -999
GRID_STEP_DEG: Final[float] = 0.05
BBOX_MARGIN_DEG: Final[float] = 0.1
"""Pixels within this margin of a region's bounding box are cut, so a ring outside is available."""
RING_DEG: Final[float] = 0.1
"""A pixel within this distance of a region polygon, outside it, is in the ring."""
SLOT_TO_END: Final[np.timedelta64] = np.timedelta64(30, "m")
"""A SARAH-3 snapshot stamped t stands for the half-hour ending t + 30 minutes (experiment 744)."""

# CAMS grid points of `CAMS_public_points` nearest the regions, for the SARAH-3 check.
CAMS_CHECK_POINTS: Final[dict[str, tuple[float, float]]] = {
    "gb_07": (53.4, -0.8),
    "gb_11": (52.9, -0.7),
}


def region_polygons() -> dict[int, object]:
    """Return each series' NESO region polygon.

    Returns:
        A mapping from series to a shapely geometry in EPSG:4326.
    """
    path = next(E749_DIR.glob(REGIONS_GEOJSON_GLOB))
    features = json.loads(path.read_text())["features"]
    wanted = {code: series for series, code in REGION_OF_SERIES.items()}
    out = {
        wanted[f["properties"]["GSPs"]]: shape(f["geometry"])
        for f in features
        if f["properties"]["GSPs"] in wanted
    }
    if set(out) != set(SERIES):
        msg = f"region polygons found for {sorted(out)}, expected {sorted(SERIES)}"
        raise ValueError(msg)
    return out


def map_points() -> dict[int, tuple[float, float]]:
    """Return each series' map point as (latitude, longitude).

    Returns:
        A mapping from series to the coordinates in NGED's site list.
    """
    frame = pl.read_parquet(METADATA).filter(pl.col("time_series_id").is_in(list(SERIES)))
    return {
        int(r["time_series_id"]): (float(r["latitude"]), float(r["longitude"]))
        for r in frame.iter_rows(named=True)
    }


def contains(*, polygon: object, lat: float, lon: float) -> bool:
    """Return whether a polygon contains the point (lat, lon).

    Args:
        polygon: A shapely geometry in EPSG:4326.
        lat: Latitude in degrees north.
        lon: Longitude in degrees east.

    Returns:
        True if the point lies inside.
    """
    return bool(polygon.contains(Point(lon, lat)))  # ty: ignore[unresolved-attribute]
