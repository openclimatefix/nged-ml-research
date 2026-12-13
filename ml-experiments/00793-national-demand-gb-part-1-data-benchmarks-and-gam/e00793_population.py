"""Experiment 793: population weights of the 14 GSP groups and of Great Britain.

Each census output area is assigned to the distribution licence area (one per GSP group) whose
polygon contains its centroid, in the British National Grid (EPSG:27700) that both files use. A
centroid that falls just outside every polygon, on a coast, goes to the nearest polygon, and the
script prints how many people that moves. NESO's GeoJSON names each area by an `ID` and a `Name`;
`LICENCE_AREA_LETTERS` asserts the pairing rather than trusting either field alone.

Two weight tables are written to the experiment's `tables/` folder:

- `population_h3.parquet`: `series_id`, `h3_index` (`Int64`, resolution 5, as the production ENS
  table stores it), and `weight`. An output area whose cell holds no ENS row goes to the nearest
  ENS cell.
- `population_era5.parquet`: `group`, `latitude`, `longitude`, and `weight` on the 0.25 degree
  ERA5 grid, which `e00793_era5.py build` reads.

Each series' weights sum to 1; `series_id` (or `group`) is a GSP group letter or `GB`. A real run
writes only once the code review's marker records every script as it is now; `--smoke` writes
under the smoke folder instead.

```bash
.venv/bin/python ml-experiments/<this folder>/e00793_population.py [--smoke]
```
"""

import argparse
import json
from pathlib import Path
from typing import Final

import h3
import numpy as np
import polars as pl
import shapely
from e00793_ens import ens_cells
from e00793_gate import gate_or_smoke
from e00793_settings import EXPERIMENT_DIR, GB_PATHS, GB_REGIONS, NATIONAL_SERIES_ID
from e00793_sources import read_output_areas
from pyproj import Transformer
from shapely.geometry import shape

LICENCE_AREA_LETTERS: Final[dict[int, str]] = {
    10: "_A",
    11: "_B",
    12: "_C",
    13: "_D",
    14: "_E",
    15: "_F",
    16: "_G",
    17: "_P",
    18: "_N",
    19: "_J",
    20: "_H",
    21: "_K",
    22: "_L",
    23: "_M",
}
"""NESO's licence-area `ID` and the GSP group letter of each area."""
GB_BOUNDS: Final[dict[str, tuple[float, float]]] = {
    "latitude": (49.8, 61.0),
    "longitude": (-8.8, 1.8),
}
"""Every licence area must lie inside these bounds once reprojected, degrees."""
H3_RESOLUTION: Final[int] = 5
ERA5_STEP_DEGREES: Final[float] = 0.25
TABLES_DIR: Final[Path] = EXPERIMENT_DIR / "tables"


def licence_areas(*, path: Path) -> dict[str, shapely.Geometry]:
    """Read the 14 licence areas, keyed by GSP group letter, checking the ID and letter pairing.

    Args:
        path: NESO's GeoJSON, EPSG:27700.

    Returns:
        Group letter mapped to its polygon.

    Raises:
        ValueError: If the file's CRS, an ID, a name, or the reprojected bounds are unexpected.
    """
    collection = json.loads(path.read_text())
    crs = collection.get("crs", {}).get("properties", {}).get("name", "")
    if not crs.endswith("27700"):
        msg = f"the licence areas are in {crs!r}, not EPSG:27700"
        raise ValueError(msg)
    areas: dict[str, shapely.Geometry] = {}
    for feature in collection["features"]:
        properties = feature["properties"]
        letter = LICENCE_AREA_LETTERS.get(int(properties["ID"]))
        if letter is None or letter != properties["Name"]:
            msg = f"licence area ID {properties['ID']} is named {properties['Name']}, not {letter}"
            raise ValueError(msg)
        areas[letter] = shape(feature["geometry"])
    if set(areas) != set(GB_REGIONS):
        msg = f"the licence areas are {sorted(areas)}, not the 14 GSP groups"
        raise ValueError(msg)
    check_extent(geometries=list(areas.values()))
    return areas


def check_extent(*, geometries: list[shapely.Geometry]) -> None:
    """Refuse polygons whose vertices, reprojected to degrees, leave `GB_BOUNDS`.

    The check reprojects every vertex, not the corners of the British National Grid bounding box:
    the grid is rotated against the meridians, so the box's empty north-east corner, in the North
    Sea, lies about 0.9 degrees east of any land.

    Args:
        geometries: Polygons in EPSG:27700.

    Raises:
        ValueError: If the vertices' extent lies outside `GB_BOUNDS`.
    """
    transformer = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
    vertices = shapely.get_coordinates(geometries)
    lon, lat = transformer.transform(vertices[:, 0], vertices[:, 1])
    lat_span = (float(np.min(lat)), float(np.max(lat)))
    lon_span = (float(np.min(lon)), float(np.max(lon)))
    low_lat, high_lat = GB_BOUNDS["latitude"]
    low_lon, high_lon = GB_BOUNDS["longitude"]
    if not (
        low_lat <= lat_span[0] < lat_span[1] <= high_lat
        and low_lon <= lon_span[0] < lon_span[1] <= high_lon
    ):
        msg = (
            f"the licence areas span latitude {lat_span} and longitude {lon_span}, "
            f"outside {GB_BOUNDS}"
        )
        raise ValueError(msg)


def assign_groups(*, areas: pl.DataFrame, polygons: dict[str, shapely.Geometry]) -> pl.DataFrame:
    """Assign each output area to the licence area containing its centroid, else the nearest.

    Args:
        areas: Output areas with `easting` and `northing`.
        polygons: The output of `licence_areas`.

    Returns:
        The areas with `group` and `assigned_by` (`contains` or `nearest`).

    Raises:
        ValueError: If a centroid falls inside two licence areas.
    """
    x, y = areas["easting"].to_numpy(), areas["northing"].to_numpy()
    letters = list(polygons)
    inside = np.column_stack([shapely.contains_xy(polygons[letter], x, y) for letter in letters])
    if (inside.sum(axis=1) > 1).any():
        msg = f"{int((inside.sum(axis=1) > 1).sum())} centroids fall inside two licence areas"
        raise ValueError(msg)
    group = np.where(inside.any(axis=1), np.array(letters)[inside.argmax(axis=1)], "")
    outside = np.flatnonzero(~inside.any(axis=1))
    if outside.size:
        points = shapely.points(x[outside], y[outside])
        distances = np.column_stack(
            [shapely.distance(polygons[letter], points) for letter in letters]
        )
        group[outside] = np.array(letters)[distances.argmin(axis=1)]
    return areas.with_columns(
        group=pl.Series(group),
        assigned_by=pl.Series(np.where(inside.any(axis=1), "contains", "nearest")),
    )


def normalised(*, frame: pl.DataFrame, by: str) -> pl.DataFrame:
    """Divide each row's `population` by its series' total, as `weight`.

    Args:
        frame: Rows with `population` and the series column `by`.
        by: The series column.

    Returns:
        The rows with `weight`, which sums to 1 per series.
    """
    return frame.with_columns(weight=pl.col("population") / pl.col("population").sum().over(by))


def with_national(*, frame: pl.DataFrame, by: str, keys: list[str]) -> pl.DataFrame:
    """Append the national series, the sum over every group, to a per-group population table.

    Args:
        frame: Rows with `by`, `keys`, and `population`.
        by: The series column.
        keys: The location columns.

    Returns:
        The groups' rows and the national rows.
    """
    national = (
        frame.group_by(keys)
        .agg(pl.col("population").sum())
        .with_columns(pl.lit(NATIONAL_SERIES_ID).alias(by))
    )
    return pl.concat([frame, national.select(frame.columns)])


def nearest_cells(*, cells: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Map each cell to the nearest target cell by great-circle distance between centres.

    Args:
        cells: H3 cells (`int`).
        targets: The cells allowed.

    Returns:
        The nearest target of each cell.
    """
    target_centres = np.radians(
        np.array([h3.cell_to_latlng(h3.int_to_str(int(cell))) for cell in targets])
    )
    result = np.empty_like(cells)
    for index, cell in enumerate(cells):
        lat, lon = np.radians(h3.cell_to_latlng(h3.int_to_str(int(cell))))
        haversine = (
            np.sin((target_centres[:, 0] - lat) / 2) ** 2
            + np.cos(lat)
            * np.cos(target_centres[:, 0])
            * np.sin((target_centres[:, 1] - lon) / 2) ** 2
        )
        result[index] = targets[int(np.argmin(haversine))]
    return result


def build_weights(
    *, areas: pl.DataFrame, allowed_cells: np.ndarray
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build the H3 and ERA5 weight tables from assigned output areas.

    Args:
        areas: The output of `assign_groups`.
        allowed_cells: The H3 cells of the production ENS table.

    Returns:
        The H3 table (`series_id`, `h3_index`, `weight`, `population`) and the ERA5 table
        (`group`, `latitude`, `longitude`, `weight`, `population`).
    """
    transformer = Transformer.from_crs("EPSG:27700", "EPSG:4326", always_xy=True)
    lon, lat = transformer.transform(areas["easting"].to_numpy(), areas["northing"].to_numpy())
    cells = np.array(
        [
            h3.str_to_int(h3.latlng_to_cell(a, o, H3_RESOLUTION))
            for a, o in zip(lat, lon, strict=True)
        ],
        dtype=np.int64,
    )
    missing = np.setdiff1d(np.unique(cells), allowed_cells)
    if missing.size:
        replacement = dict(
            zip(
                missing.tolist(),
                nearest_cells(cells=missing, targets=allowed_cells).tolist(),
                strict=True,
            )
        )
        cells = np.array([replacement.get(int(cell), int(cell)) for cell in cells], dtype=np.int64)
    located = areas.with_columns(
        h3_index=pl.Series(cells),
        latitude=pl.Series(np.round(lat / ERA5_STEP_DEGREES) * ERA5_STEP_DEGREES),
        longitude=pl.Series(np.round(lon / ERA5_STEP_DEGREES) * ERA5_STEP_DEGREES),
    )
    h3_table = located.group_by("group", "h3_index").agg(pl.col("population").sum())
    h3_table = normalised(
        frame=with_national(
            frame=h3_table.rename({"group": "series_id"}), by="series_id", keys=["h3_index"]
        ),
        by="series_id",
    ).sort("series_id", "h3_index")
    era5 = located.group_by("group", "latitude", "longitude").agg(pl.col("population").sum())
    era5 = normalised(
        frame=with_national(frame=era5, by="group", keys=["latitude", "longitude"]), by="group"
    ).sort("group", "latitude", "longitude")
    print(
        f"{missing.size} H3 cells holding output areas have no ENS row and were moved to the "
        "nearest ENS cell."
    )
    return h3_table, era5


def main() -> None:
    """Build and write both weight tables, and print the population of each group."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="write under the smoke folder")
    args = parser.parse_args()
    root = gate_or_smoke(smoke=args.smoke, marker="code_review")
    out = root / "tables" if args.smoke else TABLES_DIR
    polygons = licence_areas(path=GB_PATHS.licence_areas)
    areas = assign_groups(
        areas=read_output_areas(
            england_wales=GB_PATHS.oa_england_wales, scotland=GB_PATHS.oa_scotland
        ),
        polygons=polygons,
    )
    moved = areas.filter(pl.col("assigned_by") == "nearest")
    print(
        f"{areas.height} output areas, {areas['population'].sum():,.0f} people; "
        f"{moved.height} centroids outside every licence area ({moved['population'].sum():,.0f} "
        "people) went to the nearest area."
    )
    print(
        areas.group_by("group")
        .agg(output_areas=pl.len(), population=pl.col("population").sum())
        .sort("group")
    )
    h3_table, era5 = build_weights(areas=areas, allowed_cells=np.array(sorted(ens_cells())))
    out.mkdir(parents=True, exist_ok=True)
    h3_table.select("series_id", "h3_index", "weight").write_parquet(out / "population_h3.parquet")
    era5.select("group", "latitude", "longitude", "weight").write_parquet(
        out / "population_era5.parquet"
    )
    sums = h3_table.group_by("series_id").agg(pl.col("weight").sum())
    print(f"H3 weights: {h3_table.height} rows; weight sums {sorted(set(sums['weight'].round(9)))}")
    print(
        f"ERA5 weights: {era5.height} rows over "
        f"{era5.select('latitude', 'longitude').n_unique()} grid points"
    )


if __name__ == "__main__":
    main()
