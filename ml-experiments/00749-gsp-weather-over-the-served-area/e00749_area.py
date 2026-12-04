"""Experiment 749: the served-area weights and the area-mean and home-cell weather tables (CPU).

The served area of a grid supply point (GSP) is the GSP's region polygon in NESO's GSP region
map (`neso/unzipped/Proj_4326/GSP_regions_4326_20260209.geojson` in the data folder, EPSG:4326,
NESO Open Data Licence), selected by its `GSPs` property: `BICF_1` for Bicker Fen (series 28) and
`WALP_B` for Walpole's NGED side (series 27). The build asserts that each region contains at least
99% of the union of the area polygons of the Primaries the GSP feeds (`NGED/metadata.parquet`'s
`area_wkt`, mapped through `substation_hierarchy_2026-10-15/Substations.csv`); the descriptive
check reports both areas. The region is filled with H3 resolution-9 cells, each counted by its
centroid. Two weightings follow from the fill:

- ENS: each H3 resolution-5 cell gets the share of resolution-9 cells whose parent it is;
- ERA5: each 0.25-degree point of experiment 607's box gets the share of resolution-9 centroids
  nearest to it (nearest latitude and nearest longitude, as the stage 1 pilot assigns a series).

The "home" weighting puts weight 1 on the GSP's own cell: the metadata's `h3_res_5` for ENS, and
the box point nearest the GSP's map point for ERA5. Arm A reads the "area" tables and arm P the
"home" tables, which the same code builds.

ENS tables, one row per (series, kind, origin, valid time) for every daily 00:00 UTC run that
experiment 633's summaries hold (the runs arm R's fine-tuning and test rows use): each weighted
cell is read from the archive, upsampled to half-hours by production's
`_upsample_nwp_to_half_hourly` with the GSP's map point as the solar coordinates (as the single-cell
summaries were built), wind speed is computed per member from its two components, the cells are
weighted per member, and the members are averaged. The origin is the run plus 9 hours and the valid
times run from 30 minutes to 351 hours after it. Each run's home-cell rows are compared with the
summary file's `mean_*` columns, and must match to within 1e-5.

ERA5 tables, one row per (series, kind, half-hour) from 2019-09-01 to 2026-10-31 23:00 UTC: each
weighted box point is put on the half-hourly grid by the stage 1 pilot's `half_hourly` (2-metre
temperature in degrees C and the wind components as instants, shortwave as an hour-ending
irradiance spread by the clear-sky shape at the GSP's map point), wind speed is computed per point,
and the points are weighted. Shortwave is the hourly accumulation in J m-2 clipped at zero over
3,600 s. ERA5T rows (`expver` 0005, from 2026-09 for temperature and wind and 2026-10 for
shortwave) are kept. The home-cell rows are compared with experiment 607's `era5_features.parquet`.

Outputs under `<root>/inputs/` (root: `E00749_ROOT` or the data folder):

- `weights/ens_weights.parquet`, `weights/era5_weights.parquet`, `weights/served_area.parquet`;
- `ens_runs/init=YYYY-MM-DD.parquet` (one per run, resumable), then `ens/{kind}/{site}.parquet`
  keyed `origin_us`, `valid_us` like the B1 tables, with `nwp_init_us`;
- `era5/{kind}/{site}.parquet` keyed `valid_us`;
- `build_report.json`, with the known-answer differences and the peak memory.

Usage: python e00749_area.py {weights|ens|era5|consolidate|all} [--limit N] [--workers 2]
"""

import argparse
import json
import multiprocessing
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import e00749_common as k
import h3
import numpy as np
import polars as pl
import shapely
from shapely import wkt
from studies.sources import REPO_DATA_DIR

H3_FILL_RES: Final[int] = 9
H3_ENS_RES: Final[int] = 5
ERA5_STEP_DEG: Final[float] = 0.25
METADATA: Final[Path] = REPO_DATA_DIR / "NGED" / "metadata.parquet"
HIERARCHY: Final[Path] = (
    REPO_DATA_DIR / "NGED" / "substation_hierarchy_2026-10-15" / "Substations.csv"
)
ARCHIVE_DIR: Final[Path] = REPO_DATA_DIR / "NWP" / "nwp_model_id=ECMWF_ENS_0_25_degree"
PUBLICATION_DELAY: Final[timedelta] = timedelta(hours=9)
"""The native forecast origin is the run plus 9 hours (`e00087_common.PUBLICATION_DELAY`)."""
HORIZON_STEPS: Final[int] = 702
"""Half-hours from the origin to the horizon, 351 hours (as the summaries and B1 tables hold)."""
N_MEMBERS: Final[int] = 51
KNOWN_ANSWER_TOLERANCE: Final[float] = 1e-5
ENS_SOURCE: Final[dict[str, str]] = {
    "temperature_2m": "temperature_2m",
    "downward_short_wave_radiation_flux_surface": "shortwave",
    "wind_u_10m": "wind_u_10m",
    "wind_v_10m": "wind_v_10m",
}
"""The archive columns read, and their names after the upsampling."""
VARIABLES: Final[tuple[str, ...]] = ("shortwave", "temperature_2m", "wind_speed_10m")
ERA5_BOX_VARIABLES: Final[tuple[str, ...]] = ("t2m", "ssrd", "u10", "v10")
SECONDS_PER_HOUR: Final[float] = 3600.0
KELVIN: Final[float] = 273.15
CUSTOMER_TYPES: Final[tuple[str, ...]] = ("EHV Customer", "HV Customer")
NESO_REGIONS: Final[Path] = (
    k.DATA_DIR / "neso" / "unzipped" / "Proj_4326" / "GSP_regions_4326_20260209.geojson"
)
"""NESO's GSP region map (private copy in the data folder; never committed)."""
NESO_REGION_OF_SERIES: Final[dict[int, str]] = {k.SERIES_28: "BICF_1", k.SERIES_27: "WALP_B"}
"""Each GSP series' feature in the NESO map, by its `GSPs` property."""
MIN_PRIMARY_SHARE: Final[float] = 0.99
"""The smallest share of the Primary union's area that the NESO region must contain."""


def inputs_dir() -> Path:
    """Return the folder every table of this script goes in."""
    return k.experiment_root() / "inputs"


def hierarchy() -> pl.DataFrame:
    """Return every substation of the hierarchy joined to its metadata rows; raise if one is absent.

    One Primary (900019) carries two series, so a substation can take more than one row.
    """
    table = pl.read_csv(HIERARCHY).with_columns(pl.col("substation_number").cast(pl.Int32))
    meta = pl.read_parquet(METADATA).with_columns(
        pl.col("substation_type").cast(pl.String), pl.col("time_series_type").cast(pl.String)
    )
    joined = table.join(meta, on="substation_number", how="left", validate="1:m")
    if joined["time_series_id"].null_count():
        msg = "a substation of the hierarchy has no metadata row"
        raise k.BuildError(msg)
    return joined


def gsp_points() -> pl.DataFrame:
    """Return each GSP series' map point and home H3 resolution-5 cell from the metadata."""
    meta = pl.read_parquet(METADATA).filter(pl.col("time_series_id").is_in(list(k.SITE_OF_SERIES)))
    numbers = meta.select("time_series_id", "substation_number").rows()
    if {int(s): int(n) for s, n in numbers} != k.GSP_NUMBER:
        msg = f"the metadata's GSP substation numbers are {numbers}"
        raise k.BuildError(msg)
    return meta.select(
        "time_series_id",
        pl.col("latitude").cast(pl.Float64),
        pl.col("longitude").cast(pl.Float64),
        pl.col("h3_res_5").cast(pl.Int64).alias("home_h3"),
    ).sort("time_series_id")


def primary_union(*, series: int) -> shapely.Geometry:
    """Return the union of the area polygons of the Primaries the GSP feeds."""
    rows = hierarchy().filter(
        pl.col("gsp_substation_number") == k.GSP_NUMBER[series],
        pl.col("substation_type") == "Primary",
    )
    shapes = [wkt.loads(text) for text in rows["area_wkt"].to_list()]
    if not shapes or not all(s.geom_type in {"Polygon", "MultiPolygon"} for s in shapes):
        msg = f"series {series}: the Primaries' areas are not all polygons"
        raise k.BuildError(msg)
    return shapely.union_all(shapes)


def neso_region(*, series: int) -> shapely.Geometry:
    """Return the GSP's NESO region polygon, selected by its `GSPs` property.

    Args:
        series: The GSP's time series ID, 27 or 28.

    Returns:
        The region polygon in longitude and latitude (EPSG:4326).

    Raises:
        BuildError: If the map holds no feature or more than one feature with the GSP's name, or
            the region contains less than 99% of the area of the GSP's Primary union.
    """
    name = NESO_REGION_OF_SERIES[series]
    features = json.loads(NESO_REGIONS.read_text())["features"]
    found = [f for f in features if f["properties"]["GSPs"] == name]
    if len(found) != 1:
        msg = f"series {series}: {len(found)} NESO features named {name}, not 1"
        raise k.BuildError(msg)
    region = shapely.geometry.shape(found[0]["geometry"])
    union = primary_union(series=series)
    share = shapely.intersection(region, union).area / union.area
    if share < MIN_PRIMARY_SHARE:
        msg = f"series {series}: {name} holds {share:.3f} of the Primary union, under 0.99"
        raise k.BuildError(msg)
    return region


def served_area(*, series: int) -> shapely.Geometry:
    """Return the area arm A averages over: the GSP's NESO region."""
    return neso_region(series=series)


def customers(*, series: int) -> pl.DataFrame:
    """Return the map points of the EHV and HV customers the GSP feeds (no names)."""
    return (
        hierarchy()
        .filter(
            pl.col("gsp_substation_number") == k.GSP_NUMBER[series],
            pl.col("substation_type").is_in(CUSTOMER_TYPES),
        )
        .select(
            "substation_type",
            pl.col("latitude").cast(pl.Float64),
            pl.col("longitude").cast(pl.Float64),
        )
    )


def fill_cells(*, area: shapely.Geometry) -> list[int]:
    """Return the H3 resolution-9 cells whose centroids lie in the area (H3's polygon fill)."""
    shape = h3.geo_to_h3shape(shapely.geometry.mapping(area))
    return sorted(h3.str_to_int(c) for c in h3.h3shape_to_cells(shape, H3_FILL_RES))


def box_axes() -> tuple[np.ndarray, np.ndarray]:
    """Return the ERA5 box's sorted latitudes and longitudes."""
    sample = pl.read_parquet(k.ERA5_BOX_DIR / "t2m.parquet", n_rows=121 * 2)
    return (
        np.sort(sample["latitude"].unique().to_numpy()),
        np.sort(sample["longitude"].unique().to_numpy()),
    )


def nearest(*, values: np.ndarray, axis: np.ndarray) -> np.ndarray:
    """Return the axis value nearest each value (the pilot's `nearest_era5_cell`, one axis)."""
    return axis[np.abs(values[:, None] - axis[None, :]).argmin(axis=1)]


def area_weights(
    *, area: shapely.Geometry, lats: np.ndarray, lons: np.ndarray
) -> tuple[pl.DataFrame, pl.DataFrame, list[int]]:
    """Return an area's ENS cell weights, ERA5 point weights, and resolution-9 fill.

    Args:
        area: The polygon to fill.
        lats: The ERA5 box's latitudes.
        lons: The ERA5 box's longitudes.

    Returns:
        The ENS table (`h3_index`, `n_res9`, `weight`), the ERA5 table (`latitude`, `longitude`,
        `n_res9`, `weight`), and the resolution-9 cells.

    Raises:
        BuildError: If the area holds no cell or a centroid lies outside the ERA5 box.
    """
    cells = fill_cells(area=area)
    if not cells:
        msg = "the area holds no resolution-9 centroid"
        raise k.BuildError(msg)
    centroids = np.array([h3.cell_to_latlng(h3.int_to_str(c)) for c in cells])
    half = ERA5_STEP_DEG / 2
    inside = (
        (centroids[:, 0] >= lats[0] - half)
        & (centroids[:, 0] <= lats[-1] + half)
        & (centroids[:, 1] >= lons[0] - half)
        & (centroids[:, 1] <= lons[-1] + half)
    )
    if not inside.all():
        msg = f"{int((~inside).sum())} resolution-9 centroids lie outside the ERA5 box"
        raise k.BuildError(msg)
    parents = [h3.str_to_int(h3.cell_to_parent(h3.int_to_str(c), H3_ENS_RES)) for c in cells]
    ens = (
        pl.DataFrame({"h3_index": pl.Series(parents, dtype=pl.UInt64)})
        .group_by("h3_index")
        .agg(n_res9=pl.len().cast(pl.Int64))
        .with_columns(pl.col("h3_index").cast(pl.Int64), weight=pl.col("n_res9") / len(cells))
        .sort("h3_index")
    )
    era5 = (
        pl.DataFrame(
            {
                "latitude": nearest(values=centroids[:, 0], axis=lats),
                "longitude": nearest(values=centroids[:, 1], axis=lons),
            }
        )
        .group_by("latitude", "longitude")
        .agg(n_res9=pl.len().cast(pl.Int64))
        .with_columns(weight=pl.col("n_res9") / len(cells))
        .sort("latitude", "longitude")
    )
    return ens, era5, cells


def area_row(
    *, series: int, kind: str, area: shapely.Geometry, cells: list[int], point: tuple[float, float]
) -> dict:
    """Return one area's size, fill count, centroid, and centroid-to-GSP distance."""
    centre = area.centroid
    return {
        "time_series_id": series,
        "area": kind,
        "area_wkt": area.wkt,
        "area_km2": float(sum(h3.cell_area(h3.int_to_str(c), "km^2") for c in cells)),
        "n_res9": len(cells),
        "centroid_lat": float(centre.y),
        "centroid_lon": float(centre.x),
        "centroid_to_gsp_km": float(h3.great_circle_distance((centre.y, centre.x), point, "km")),
        "contains_gsp_point": bool(area.contains(shapely.Point(point[1], point[0]))),
    }


def weights() -> dict[str, pl.DataFrame]:
    """Build and check the ENS and ERA5 weight tables and the served-area table.

    Returns:
        `ens` (series, kind, `h3_index`, `n_res9`, weight), `era5` (series, kind, latitude,
        longitude, `n_res9`, weight), and `area` (per series, the NESO region and the Primary
        union: WKT, size in square km, res-9 count, centroid, and distance to the GSP's point).

    Raises:
        BuildError: If a weight set does not sum to 1, or a fill breaks `area_weights`' checks.
    """
    points = gsp_points()
    lats, lons = box_axes()
    ens_parts, era5_parts, areas = [], [], []
    for row in points.iter_rows(named=True):
        series = int(row["time_series_id"])
        point = (row["latitude"], row["longitude"])
        region = neso_region(series=series)
        ens, era5, cells = area_weights(area=region, lats=lats, lons=lons)
        union = primary_union(series=series)
        areas.append(area_row(series=series, kind="neso", area=region, cells=cells, point=point))
        areas.append(
            area_row(
                series=series,
                kind="primary_union",
                area=union,
                cells=fill_cells(area=union),
                point=point,
            )
            | {"share_inside_neso": float(shapely.intersection(region, union).area / union.area)}
        )
        home_lat = float(nearest(values=np.array([point[0]]), axis=lats)[0])
        home_lon = float(nearest(values=np.array([point[1]]), axis=lons)[0])
        home_ens = pl.DataFrame(
            {"h3_index": [row["home_h3"]], "n_res9": [0], "weight": [1.0]},
            schema_overrides={"n_res9": pl.Int64},
        )
        home_era5 = pl.DataFrame(
            {"latitude": [home_lat], "longitude": [home_lon], "n_res9": [0], "weight": [1.0]},
            schema_overrides={"n_res9": pl.Int64},
        )
        tag = {"time_series_id": pl.lit(series, dtype=pl.Int32)}
        ens_parts += [
            ens.with_columns(**tag, kind=pl.lit("area")),
            home_ens.with_columns(**tag, kind=pl.lit("home")),
        ]
        era5_parts += [
            era5.with_columns(**tag, kind=pl.lit("area")),
            home_era5.with_columns(**tag, kind=pl.lit("home")),
        ]
    order = ["time_series_id", "kind"]
    ens_w = (
        pl.concat(ens_parts, how="diagonal")
        .sort(*order, "h3_index")
        .select(*order, "h3_index", "n_res9", "weight")
    )
    era5_w = (
        pl.concat(era5_parts, how="diagonal")
        .sort(*order, "latitude", "longitude")
        .select(*order, "latitude", "longitude", "n_res9", "weight")
    )
    for name, table in (("ENS", ens_w), ("ERA5", era5_w)):
        sums = table.group_by(order).agg(pl.col("weight").sum())["weight"].to_numpy()
        if len(sums) != 2 * len(k.SITE_OF_SERIES) or not np.allclose(sums, 1.0, rtol=0, atol=1e-12):
            msg = f"the {name} weights do not sum to 1 per series and kind: {sums}"
            raise k.BuildError(msg)
    return {"ens": ens_w, "era5": era5_w, "area": pl.DataFrame(areas, infer_schema_length=None)}


def write_atomic(*, frame: pl.DataFrame, target: Path) -> None:
    """Write a Parquet file atomically."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    frame.write_parquet(temporary)
    temporary.replace(target)


def write_weights() -> dict[str, pl.DataFrame]:
    """Build the weight tables and write them under `inputs/weights/`."""
    tables = weights()
    for name, file in (("ens", "ens_weights"), ("era5", "era5_weights"), ("area", "served_area")):
        write_atomic(frame=tables[name], target=inputs_dir() / "weights" / f"{file}.parquet")
    for row in tables["area"].iter_rows(named=True):
        print(
            f"series {row['time_series_id']} {row['area']}: {row['n_res9']} res-9 cells, "
            f"{row['area_km2']:.0f} km2, centroid {row['centroid_to_gsp_km']:.1f} km from the GSP",
            flush=True,
        )
    return tables


def runs() -> list[datetime]:
    """Return the daily 00:00 UTC runs of experiment 633's ENS summaries."""
    names = sorted(p.name for p in k.SUMMARY_DIR.glob("init=*.parquet"))
    return [datetime.fromisoformat(n[5:15]).replace(tzinfo=UTC) for n in names]


def partition(*, run: datetime) -> Path:
    """Return the archive's partition folder of a run; raise if it is missing (as arm R does)."""
    found = sorted(ARCHIVE_DIR.glob(f"init_time={run:%Y-%m-%d}T00*"))
    if len(found) != 1:
        msg = f"run {run:%Y-%m-%d}: {len(found)} archive partitions, not 1"
        raise k.BuildError(msg)
    return found[0]


def cell_plan(*, ens_w: pl.DataFrame) -> pl.DataFrame:
    """Return one pseudo series per (GSP, cell) with the GSP's map point as solar coordinates.

    The upsampler groups by `time_series_id`, so each (GSP, cell) pair gets its own pseudo id; the
    same cell under two GSPs is upsampled twice, each with its own GSP's solar coordinates.
    """
    pairs = ens_w.select("time_series_id", "h3_index").unique().sort("time_series_id", "h3_index")
    return (
        pairs.rename({"time_series_id": "gsp"})
        .with_row_index("time_series_id")
        .with_columns(pl.col("time_series_id").cast(pl.Int32))
        .join(gsp_points().rename({"time_series_id": "gsp"}), on="gsp", how="left")
    )


def ens_run(*, run: datetime, ens_w: pl.DataFrame) -> pl.DataFrame:
    """Return one run's area-mean and home-cell ENS rows for both GSPs.

    Args:
        run: The 00:00 UTC run.
        ens_w: The ENS weight table.

    Returns:
        One row per (series, kind, valid time) with `nwp_init_us`, `origin_us`, `valid_us`, and
        the three variables (Float32), 702 valid times per series and kind.

    Raises:
        BuildError: If a weighted cell lacks a member or a valid time, or a value is not finite.
    """
    from ml_core.features._nwp import _upsample_nwp_to_half_hourly

    plan = cell_plan(ens_w=ens_w)
    cells = plan["h3_index"].unique().to_list()
    native = (
        pl.scan_parquet(partition(run=run) / "*.parquet")
        .select("h3_index", "ensemble_member", "valid_time", *ENS_SOURCE)
        .filter(pl.col("h3_index").is_in(cells))
        .collect()
    )
    counts = native.group_by("h3_index").agg(
        members=pl.col("ensemble_member").n_unique(),
        rows=pl.len(),
        times=pl.col("valid_time").n_unique(),
    )
    complete = counts.filter(
        (pl.col("members") == N_MEMBERS) & (pl.col("rows") == N_MEMBERS * pl.col("times"))
    )
    if complete.height != len(cells) or counts["times"].n_unique() != 1:
        msg = f"run {run:%Y-%m-%d}: a weighted cell lacks members or valid times: {counts.rows()}"
        raise k.BuildError(msg)
    keyed = (
        native.lazy()
        .join(plan.lazy().select("time_series_id", "h3_index"), on="h3_index", how="inner")
        .drop("h3_index")
        .with_columns(nwp_init_time=pl.lit(run).cast(pl.Datetime("us", "UTC")))
    )
    half = (
        _upsample_nwp_to_half_hourly(
            keyed, solar_coordinates=plan.lazy().select("time_series_id", "latitude", "longitude")
        )
        .collect()
        .rename({s: n for s, n in ENS_SOURCE.items() if s != n})
        .with_columns(wind_speed_10m=(pl.col("wind_u_10m") ** 2 + pl.col("wind_v_10m") ** 2).sqrt())
    )
    origin = run + PUBLICATION_DELAY
    half = half.filter(
        pl.col("valid_time") > origin,
        pl.col("valid_time") <= origin + timedelta(minutes=30 * HORIZON_STEPS),
    )
    weighted = (
        half.join(
            plan.select("time_series_id", "gsp", "h3_index"), on="time_series_id", how="inner"
        )
        .join(
            ens_w.rename({"time_series_id": "gsp"}),
            on=["gsp", "h3_index"],
            how="inner",
        )
        .group_by("gsp", "kind", "ensemble_member", "valid_time")
        .agg(
            *[(pl.col(v) * pl.col("weight")).sum().alias(v) for v in VARIABLES], pl.len().alias("n")
        )
    )
    expected_cells = ens_w.group_by("time_series_id", "kind").agg(pl.len().alias("cells"))
    short = weighted.join(
        expected_cells.rename({"time_series_id": "gsp"}), on=["gsp", "kind"], how="left"
    ).filter(pl.col("n") != pl.col("cells"))
    if short.height:
        msg = f"run {run:%Y-%m-%d}: {short.height} member half-hours miss a weighted cell"
        raise k.BuildError(msg)
    weighted = weighted.group_by("gsp", "kind", "valid_time").agg(
        *[pl.col(v).mean() for v in VARIABLES], pl.col("ensemble_member").n_unique().alias("m")
    )
    out = weighted.rename({"gsp": "time_series_id"}).sort("time_series_id", "kind", "valid_time")
    sizes = out.group_by("time_series_id", "kind").agg(pl.len().alias("rows"))
    if not (out["m"] == N_MEMBERS).all() or not (sizes["rows"] == HORIZON_STEPS).all():
        msg = f"run {run:%Y-%m-%d}: rows per series and kind {sizes.rows()}"
        raise k.BuildError(msg)
    if expected_cells.height != sizes.height:
        msg = f"run {run:%Y-%m-%d}: {sizes.height} series-kind pairs, not {expected_cells.height}"
        raise k.BuildError(msg)
    values = out.select(VARIABLES).to_numpy()
    if not np.isfinite(values).all():
        msg = f"run {run:%Y-%m-%d}: a weighted value is not finite"
        raise k.BuildError(msg)
    return out.select(
        pl.col("time_series_id").cast(pl.Int32),
        "kind",
        nwp_init_us=pl.lit(int(run.timestamp() * 1_000_000), dtype=pl.Int64),
        origin_us=pl.lit(int(origin.timestamp() * 1_000_000), dtype=pl.Int64),
        valid_us=pl.col("valid_time").dt.epoch("us"),
        **{v: pl.col(v).cast(pl.Float32) for v in VARIABLES},
    )


def known_answer_ens(*, run: datetime, frame: pl.DataFrame) -> float:
    """Return the largest gap of the run's home-cell rows from the summary file's `mean_*`.

    The summary is compared on the series that `frame` holds, which is both GSPs in the build.
    """
    home = frame.filter(pl.col("kind") == "home").with_columns(
        valid_time=pl.from_epoch("valid_us", time_unit="us").dt.replace_time_zone("UTC")
    )
    summary = pl.read_parquet(k.SUMMARY_DIR / f"init={run:%Y-%m-%d}.parquet").filter(
        pl.col("time_series_id").is_in(home["time_series_id"].unique().to_list())
    )
    joined = summary.join(home, on=["time_series_id", "valid_time"], how="full", validate="1:1")
    if joined.height != summary.height or joined.height != home.height:
        msg = f"run {run:%Y-%m-%d}: the home rows and the summary hold different keys"
        raise k.BuildError(msg)
    gaps = joined.select(
        *[
            (pl.col(f"mean_{v}").cast(pl.Float64) - pl.col(v).cast(pl.Float64)).abs().max()
            for v in VARIABLES
        ]
    ).to_numpy()
    return float(np.max(gaps))


def build_one_run(*, run: datetime) -> str:
    """Build, check, and write one run's ENS rows if absent; return a progress line."""
    target = inputs_dir() / "ens_runs" / f"init={run:%Y-%m-%d}.parquet"
    if target.exists():
        return f"{run:%Y-%m-%d}: exists"
    started = time.monotonic()
    ens_w = pl.read_parquet(inputs_dir() / "weights" / "ens_weights.parquet")
    frame = ens_run(run=run, ens_w=ens_w)
    gap = known_answer_ens(run=run, frame=frame)
    if gap > KNOWN_ANSWER_TOLERANCE:
        msg = f"run {run:%Y-%m-%d}: the home cell differs from the summary by {gap}"
        raise k.BuildError(msg)
    write_atomic(frame=frame.with_columns(known_answer_gap=pl.lit(gap)), target=target)
    seconds = time.monotonic() - started
    return f"{run:%Y-%m-%d}: {frame.height:,} rows, home gap {gap:.2e}, {seconds:.1f} s"


def build_ens(*, limit: int | None, workers: int) -> None:
    """Build every run's ENS rows in up to `workers` spawned processes (1 Polars thread each)."""
    todo = runs()[:limit]
    for run in todo:
        partition(run=run)
    os.environ["POLARS_MAX_THREADS"] = "1"
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = [pool.submit(build_one_run, run=run) for run in todo]
        for i, future in enumerate(futures, 1):
            line = future.result()
            if i % 50 == 0 or i == len(futures) or "exists" not in line:
                print(f"[{i}/{len(futures)}] {line}", flush=True)


def consolidate() -> dict[str, object]:
    """Gather the per-run rows into one table per kind and site, and check them.

    Returns:
        The run count, the row count per table, and the largest home-cell gap over all runs.

    Raises:
        BuildError: If a run's file is missing or a table has a duplicate key or the wrong count.
    """
    expected = runs()
    files = [inputs_dir() / "ens_runs" / f"init={r:%Y-%m-%d}.parquet" for r in expected]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        msg = f"{len(missing)} runs are not built, such as {missing[:3]}"
        raise k.BuildError(msg)
    table = pl.concat([pl.read_parquet(f) for f in files])
    if (table["nwp_init_us"] > table["origin_us"]).any():
        msg = "a run's init time is after its origin"
        raise k.BuildError(msg)
    report: dict[str, object] = {
        "runs": len(expected),
        "largest_home_gap_from_summaries": float(table["known_answer_gap"].max()),  # ty: ignore[invalid-argument-type]
    }
    for (series, kind), group in table.group_by("time_series_id", "kind"):
        site = k.SITE_OF_SERIES[int(series)]  # ty: ignore[invalid-argument-type]
        part = group.drop("known_answer_gap").sort("origin_us", "valid_us")
        if part.select("origin_us", "valid_us").is_duplicated().any():
            msg = f"{site} {kind}: duplicate (origin, valid) keys"
            raise k.BuildError(msg)
        if part.height != len(expected) * HORIZON_STEPS:
            msg = f"{site} {kind}: {part.height} rows, not {len(expected) * HORIZON_STEPS}"
            raise k.BuildError(msg)
        write_atomic(
            frame=part.drop("time_series_id", "kind"),
            target=inputs_dir() / "ens" / str(kind) / f"{site}.parquet",
        )
        report[f"ens_{kind}_{site}_rows"] = part.height
    print("consolidated:", report, flush=True)
    return report


def era5_hourly(*, era5_w: pl.DataFrame) -> pl.DataFrame:
    """Return the box's hourly temperature (C), shortwave (W m-2), and wind at the points."""
    points = era5_w.select("latitude", "longitude").unique()
    frame = None
    for name in ERA5_BOX_VARIABLES:
        part = (
            pl.scan_parquet(k.ERA5_BOX_DIR / f"{name}.parquet")
            .join(points.lazy(), on=["latitude", "longitude"], how="inner")
            .select(
                "latitude",
                "longitude",
                "time",
                pl.col("value").alias(name),
                pl.col("expver").alias(f"expver_{name}"),
            )
            .collect()
        )
        frame = (
            part
            if frame is None
            else frame.join(part, on=["latitude", "longitude", "time"], how="inner", validate="1:1")
        )
    assert frame is not None
    return frame.with_columns(
        temperature_2m=pl.col("t2m") - KELVIN,
        shortwave=pl.col("ssrd").clip(lower_bound=0.0) / SECONDS_PER_HOUR,
    )


def era5_weighted(*, era5_w: pl.DataFrame) -> pl.DataFrame:
    """Return the half-hourly weighted ERA5 values of every (series, kind) in `era5_w`.

    Each point's hourly values go through the pilot's `half_hourly` with the GSP's coordinates for
    the solar geometry, wind speed is taken per point, and the points are then averaged with the
    kind's weights.

    Args:
        era5_w: Rows of `time_series_id`, `kind`, `latitude`, `longitude`, and `weight`.

    Returns:
        Rows of `time_series_id`, `kind`, `valid_time`, and the three variables.

    Raises:
        BuildError: If a value is not finite, or the half-hourly grid has a gap or a missing point.
    """
    import stage1_inputs as pilot  # ty: ignore[unresolved-import]

    hourly = era5_hourly(era5_w=era5_w)
    tables = []
    for row in gsp_points().iter_rows(named=True):
        series = int(row["time_series_id"])
        mine = era5_w.filter(pl.col("time_series_id") == series)
        if mine.is_empty():
            continue
        pieces = []
        for lat, lon in (
            mine.select("latitude", "longitude").unique().sort("latitude", "longitude").rows()
        ):
            one = hourly.filter((pl.col("latitude") == lat) & (pl.col("longitude") == lon)).sort(
                "time"
            )
            grid = pilot.half_hourly(
                hourly=one.select("time", "temperature_2m", "u10", "v10", "shortwave"),
                instants=["temperature_2m", "u10", "v10"],
                period=[],
                irradiance=["shortwave"],
                latitude=row["latitude"],
                longitude=row["longitude"],
            )
            pieces.append(
                grid.with_columns(
                    wind_speed_10m=(pl.col("u10") ** 2 + pl.col("v10") ** 2).sqrt(),
                    latitude=pl.lit(lat),
                    longitude=pl.lit(lon),
                )
            )
        points_half = pl.concat(pieces)
        for kind in mine["kind"].unique().sort().to_list():
            w = mine.filter(pl.col("kind") == kind).select("latitude", "longitude", "weight")
            table = (
                points_half.join(w, on=["latitude", "longitude"], how="inner")
                .group_by("valid_time")
                .agg(
                    *[(pl.col(v) * pl.col("weight")).sum().alias(v) for v in VARIABLES],
                    pl.len().alias("n"),
                )
                .sort("valid_time")
            )
            steps = table["valid_time"].diff().drop_nulls().unique().to_list()
            if steps != [timedelta(minutes=30)] or not (table["n"] == w.height).all():
                msg = f"series {series} {kind}: the ERA5 grid has a gap or a missing point"
                raise k.BuildError(msg)
            if not np.isfinite(table.select(VARIABLES).to_numpy()).all():
                msg = f"series {series} {kind}: an ERA5 value is not finite"
                raise k.BuildError(msg)
            tables.append(
                table.select("valid_time", *VARIABLES).with_columns(
                    time_series_id=pl.lit(series, dtype=pl.Int64), kind=pl.lit(kind)
                )
            )
    return pl.concat(tables).select("time_series_id", "kind", "valid_time", *VARIABLES)


def build_era5() -> dict[str, object]:
    """Build, check, and write the ERA5 area-mean and home-point tables.

    Returns:
        The row counts, the ERA5T row counts, and the known-answer gaps from `era5_features`.

    Raises:
        BuildError: If the home point's temperature or wind speed differs from experiment 607's
            `era5_features` by more than 1e-5. `era5_weighted` raises on gaps and non-finite
            values.
    """
    era5_w = pl.read_parquet(inputs_dir() / "weights" / "era5_weights.parquet")
    hourly = era5_hourly(era5_w=era5_w)
    report: dict[str, object] = {
        "era5t_hours_by_variable": {
            v: int(
                hourly.filter(pl.col(f"expver_{v}") == "0005").select(pl.struct("time")).n_unique()
            )
            for v in ERA5_BOX_VARIABLES
        }
    }
    weighted = era5_weighted(era5_w=era5_w)
    features = pl.read_parquet(k.ERA5_FEATURES)
    for series, site in k.SITE_OF_SERIES.items():
        for kind in k.KINDS:
            table = weighted.filter((pl.col("time_series_id") == series) & (pl.col("kind") == kind))
            if kind == "home":
                stored = features.filter(pl.col("time_series_id") == series).select(
                    "valid_time", *VARIABLES
                )
                joined = stored.join(table, on="valid_time", how="inner", suffix="_mine")
                gaps = {
                    v: float((joined[v].cast(pl.Float64) - joined[f"{v}_mine"]).abs().max())  # ty: ignore[invalid-argument-type]
                    for v in VARIABLES
                }
                report[f"era5_home_gap_{site}"] = gaps | {
                    "rows": joined.height,
                    "stored_rows": stored.height,
                }
                if (
                    max(gaps["temperature_2m"], gaps["wind_speed_10m"]) > KNOWN_ANSWER_TOLERANCE
                    or joined.height != stored.height
                ):
                    msg = f"{site}: the ERA5 home point differs from era5_features: {gaps}"
                    raise k.BuildError(msg)
            out = table.select(
                valid_us=pl.col("valid_time").dt.epoch("us"),
                **{v: pl.col(v).cast(pl.Float32) for v in VARIABLES},
            )
            write_atomic(frame=out, target=inputs_dir() / "era5" / kind / f"{site}.parquet")
            report[f"era5_{kind}_{site}_rows"] = out.height
    print("ERA5:", report, flush=True)
    return report


def write_report(*, parts: dict[str, object]) -> None:
    """Merge `parts` into `build_report.json` with the process's peak memory."""
    path = inputs_dir() / "build_report.json"
    body = json.loads(path.read_text()) if path.exists() else {}
    body.update(parts)
    body["peak_rss_mb_parent"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    body["peak_rss_mb_children"] = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    body["written_utc"] = datetime.now(tz=UTC).isoformat()
    path.write_text(json.dumps(body, indent=1, default=str))


def main() -> None:
    """Run the command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("weights", "ens", "era5", "consolidate", "all"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers > 2:
        parser.error("at most 2 workers")
    parts: dict[str, object] = {}
    if args.command in {"weights", "all"}:
        tables = write_weights()
        parts["weights"] = {
            "ens": tables["ens"].to_dicts(),
            "era5": tables["era5"].to_dicts(),
            "area": tables["area"].drop("area_wkt").to_dicts(),
        }
    if args.command in {"ens", "all"}:
        build_ens(limit=args.limit, workers=args.workers)
    if args.command in {"consolidate", "all"}:
        parts["ens"] = consolidate()
    if args.command in {"era5", "all"}:
        parts["era5"] = build_era5()
    write_report(parts=parts)


if __name__ == "__main__":
    main()
