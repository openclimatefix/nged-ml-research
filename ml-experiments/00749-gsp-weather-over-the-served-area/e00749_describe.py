"""Experiment 749: the descriptive check before any fit, and the pre-fit stop rule (CPU).

For each grid supply point (GSP) the check reports two areas: the NESO GSP region, which arm A
averages over, and the union of the Primaries' area polygons, which the plan first named. For each
area it reports the size, the overlap of the two, the ENS H3 resolution-5 cells with their weights,
the distinct 0.25-degree source points behind those cells (production's
`geo.h3.compute_h3_grid_weights`, the mapping the ENS archive was built with), and the correlation
and root-mean-square (RMS) difference between the area mean and the home cell, in ENS and in ERA5,
for shortwave, 2-metre temperature, and 10-metre wind speed at midday (valid times 09:00 to 15:00
UTC inclusive).

- The NESO region's ENS figures use every run in `inputs/ens/` (built by `e00749_area.py`).
- The Primary union's ENS means are built here, by `e00749_area.ens_run` with the union's weights,
  on every 7th run, and the NESO region's figures are repeated on the same runs for comparison.
- ERA5 figures use every half-hour from 2019-09-01 to 2026-10-31.

It also reports how ERA5's home-point shortwave, which both arms' new columns read in pre-training,
relates to the CAMS shortwave arm R's single-cell pre-training columns read; and the counts of the
EHV and HV customers each GSP feeds, with each customer's distance from both areas (no names).

Stop rule (the plan's decision rule, applied to the NESO region): stop before fitting if the
region's ENS weights fall on the same 0.25-degree source points as the home cell, or the
correlation of area-mean and home-cell midday ENS shortwave exceeds 0.995 at both GSPs. The script
exits 6 when the rule fires.

Outputs: `describe/describe.json` under the experiment root, and `served_area_map.svg` in the
experiment's docs folder (or `--out`), run through `npx svgo@4`.

Usage: python e00749_describe.py [--out DIR] [--every 7]
"""

import argparse
import json
import resource
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import altair as alt
import e00749_area as area
import e00749_common as k
import h3
import numpy as np
import polars as pl
import shapely
from plotting import ocf_theme  # registers and enables the OCF theme
from shapely.ops import nearest_points

WIDTH: Final[int] = 680
"""`studies.charts.CONTENT_WIDTH_PX`, the width of the docs text column."""
DOCS: Final[Path] = k.REPO_DIR / "docs" / "ml-experiments" / k.NAME
MIDDAY_MINUTES: Final[tuple[int, int]] = (9 * 60, 15 * 60)
"""Valid times from 09:00 to 15:00 UTC inclusive."""
STOP_CORRELATION: Final[float] = 0.995
SIMPLIFY_DEG: Final[float] = 0.002
"""Outline tolerance of the map's polygons, about 200 m, to keep the SVG small."""
DAYLIGHT_WM2: Final[float] = 10.0
"""Half-hours where both shortwave values exceed this count as daylight in the CAMS comparison."""


def midday(*, column: str = "valid_time") -> pl.Expr:
    """Return the filter of valid times from 09:00 to 15:00 UTC inclusive."""
    minutes = pl.col(column).dt.hour().cast(pl.Int32) * 60 + pl.col(column).dt.minute()
    return minutes.is_between(*MIDDAY_MINUTES)


def agreement(*, frame: pl.DataFrame, a: str, b: str) -> dict[str, Any]:
    """Return the correlation, RMS difference, and mean difference (a minus b) of two columns."""
    x = frame[a].to_numpy().astype(np.float64)
    y = frame[b].to_numpy().astype(np.float64)
    return {
        "correlation": float(np.corrcoef(x, y)[0, 1]),
        "rms_difference": float(np.sqrt(np.mean((x - y) ** 2))),
        "mean_difference": float(np.mean(x - y)),
        "rows": len(x),
    }


def source_points(*, cells: pl.DataFrame) -> pl.DataFrame:
    """Return the 0.25-degree points behind weighted ENS cells, with each point's total weight."""
    from geo.h3 import compute_h3_grid_weights

    grid = compute_h3_grid_weights(
        nwp_grid_size_degrees=area.ERA5_STEP_DEG,
        h3_index=cells["h3_index"].cast(pl.UInt64).to_list(),
    )
    joined = (
        pl.DataFrame(grid)
        .with_columns(pl.col("h3_index").cast(pl.Int64))
        .join(cells.select("h3_index", "weight"), on="h3_index", how="inner")
    )
    return (
        joined.group_by("nwp_lat", "nwp_lon")
        .agg(weight=(pl.col("proportion") * pl.col("weight")).sum())
        .sort("nwp_lat", "nwp_lon")
    )


def ens_agreement(*, frame: pl.DataFrame, kind: str) -> dict[str, Any]:
    """Return area-versus-home agreement per variable on midday rows of an ENS frame."""
    wide = (
        frame.filter(pl.col("kind").is_in([kind, "home"]))
        .with_columns(valid_time=pl.from_epoch("valid_us", time_unit="us"))
        .filter(midday())
        .pivot(on="kind", index=["origin_us", "valid_us"], values=list(area.VARIABLES))
    )
    return {v: agreement(frame=wide, a=f"{v}_{kind}", b=f"{v}_home") for v in area.VARIABLES} | {
        "runs": int(wide["origin_us"].n_unique())
    }


def stored_ens(*, site: str) -> pl.DataFrame:
    """Return the built NESO-region and home-cell ENS tables of a site in one long frame."""
    return pl.concat(
        [
            pl.read_parquet(area.inputs_dir() / "ens" / kind / f"{site}.parquet").with_columns(
                kind=pl.lit(kind)
            )
            for kind in k.KINDS
        ],
        how="diagonal",
    )


def union_ens(*, series: int, ens_union: pl.DataFrame, runs: list[datetime]) -> pl.DataFrame:
    """Return the Primary union's and home cell's ENS means on the given runs."""
    home = pl.read_parquet(area.inputs_dir() / "weights" / "ens_weights.parquet").filter(
        pl.col("time_series_id") == series, pl.col("kind") == "home"
    )
    weights = pl.concat(
        [
            ens_union.with_columns(
                time_series_id=pl.lit(series, dtype=pl.Int32), kind=pl.lit("union")
            ).select(home.columns),
            home,
        ]
    )
    parts = []
    for run in runs:
        frame = area.ens_run(run=run, ens_w=weights)
        if area.known_answer_ens(run=run, frame=frame) > area.KNOWN_ANSWER_TOLERANCE:
            msg = f"run {run:%Y-%m-%d}: the home cell differs from the summary"
            raise k.BuildError(msg)
        parts.append(frame)
    return pl.concat(parts)


def era5_agreement(*, frame: pl.DataFrame, kind: str) -> dict[str, Any]:
    """Return area-versus-home agreement per variable on midday rows of an ERA5 frame."""
    wide = frame.filter(pl.col("kind").is_in([kind, "home"]), midday()).pivot(
        on="kind", index="valid_time", values=list(area.VARIABLES)
    )
    return {v: agreement(frame=wide, a=f"{v}_{kind}", b=f"{v}_home") for v in area.VARIABLES}


def cams_relation(*, series: int, era5: pl.DataFrame) -> dict[str, Any]:
    """Return how ERA5's home-point shortwave relates to CAMS at the series' point, in daylight.

    CAMS is hourly and hour-ending; both half-hours of an hour take the value stamped at the end of
    the hour, as `e00418_prep.dense_weather` places it for arm R's pre-training rows.
    """
    import e00418_prep as prep418  # ty: ignore[unresolved-import]

    site = k.SITE_OF_SERIES[series]
    cams = pl.read_parquet(prep418.CAMS_PATH).filter(pl.col("site") == site)
    hourly = cams.select(pl.col("time").alias("valid_time"), pl.col("ghi_w_m2").alias("cams"))
    half = pl.concat([hourly, hourly.with_columns(pl.col("valid_time") - pl.duration(minutes=30))])
    home = era5.filter(pl.col("kind") == "home").select("valid_time", era5_sw="shortwave")
    joined = home.join(half, on="valid_time", how="inner").filter(
        (pl.col("era5_sw") > DAYLIGHT_WM2) | (pl.col("cams") > DAYLIGHT_WM2)
    )
    out = agreement(frame=joined, a="era5_sw", b="cams")
    out["era5_mean"] = float(joined["era5_sw"].mean())  # ty: ignore[invalid-argument-type]
    out["cams_mean"] = float(joined["cams"].mean())  # ty: ignore[invalid-argument-type]
    out["first"] = str(joined["valid_time"].min())
    out["last"] = str(joined["valid_time"].max())
    return out


def distance_km(*, shape: shapely.Geometry, lat: float, lon: float) -> float:
    """Return the great-circle distance from a point to a polygon in km (0 inside)."""
    point = shapely.Point(lon, lat)
    if shape.contains(point):
        return 0.0
    near = nearest_points(shape, point)[0]
    return float(h3.great_circle_distance((lat, lon), (near.y, near.x), "km"))


def cells_of(*, table: pl.DataFrame) -> list[dict[str, Any]]:
    """Return a weight table's cells as hex strings with their weights, for the report."""
    return [
        {"h3": h3.int_to_str(int(r["h3_index"])), "weight": round(float(r["weight"]), 4)}
        for r in table.iter_rows(named=True)
    ]


def describe(*, every: int) -> tuple[dict[str, Any], dict[int, dict[str, Any]]]:
    """Run the descriptive check; return the report and, per series, the map's geometry."""
    tables = area.weights()
    ens_w, era5_w = tables["ens"], tables["era5"]
    lats, lons = area.box_axes()
    points = area.gsp_points()
    runs = area.runs()[::every]
    union_era5_parts = []
    report: dict[str, Any] = {"midday_utc": "09:00 to 15:00 inclusive", "union_runs": len(runs)}
    geometry: dict[int, dict[str, Any]] = {}
    for row in points.iter_rows(named=True):
        series = int(row["time_series_id"])
        site = k.SITE_OF_SERIES[series]
        region = area.neso_region(series=series)
        union = area.primary_union(series=series)
        union_ens_w, union_era5_w, _ = area.area_weights(area=union, lats=lats, lons=lons)
        union_era5_parts.append(
            union_era5_w.with_columns(
                time_series_id=pl.lit(series, dtype=pl.Int32), kind=pl.lit("union")
            ).select(era5_w.columns)
        )
        mine = ens_w.filter(pl.col("time_series_id") == series)
        neso_cells = mine.filter(pl.col("kind") == "area")
        home_cells = mine.filter(pl.col("kind") == "home")
        neso_points = source_points(cells=neso_cells)
        home_points = source_points(cells=home_cells)
        union_points = source_points(cells=union_ens_w)
        point_set = lambda f: set(f.select("nwp_lat", "nwp_lon").rows())  # noqa: E731
        overlap = shapely.intersection(region, union).area
        stored = stored_ens(site=site)
        subset = stored.filter(
            pl.col("origin_us").is_in(
                [int((r + area.PUBLICATION_DELAY).timestamp() * 1e6) for r in runs]
            )
        )
        built_union = union_ens(series=series, ens_union=union_ens_w, runs=runs)
        sizes = {
            r["area"]: r
            for r in tables["area"].filter(pl.col("time_series_id") == series).iter_rows(named=True)
        }
        customer_rows = area.customers(series=series)
        report[site] = {
            "series": series,
            "neso_region": area.NESO_REGION_OF_SERIES[series],
            "area_km2": {
                "neso": sizes["neso"]["area_km2"],
                "primary_union": sizes["primary_union"]["area_km2"],
            },
            "centroid_to_gsp_km": {
                "neso": sizes["neso"]["centroid_to_gsp_km"],
                "primary_union": sizes["primary_union"]["centroid_to_gsp_km"],
            },
            "contains_gsp_point": {
                "neso": sizes["neso"]["contains_gsp_point"],
                "primary_union": sizes["primary_union"]["contains_gsp_point"],
            },
            "share_of_union_inside_neso": float(overlap / union.area),
            "share_of_neso_covered_by_union": float(overlap / region.area),
            "ens_cells": {
                "neso": cells_of(table=neso_cells),
                "primary_union": cells_of(table=union_ens_w),
                "home": h3.int_to_str(int(home_cells["h3_index"][0])),
                "home_weight_in_neso": float(
                    neso_cells.filter(pl.col("h3_index") == home_cells["h3_index"][0])[
                        "weight"
                    ].sum()
                ),
            },
            "distinct_source_points": {
                "neso": neso_points.height,
                "primary_union": union_points.height,
                "home": home_points.rows(),
                "neso_equals_home": point_set(neso_points) == point_set(home_points),
                "union_equals_home": point_set(union_points) == point_set(home_points),
            },
            "era5_points": {
                "neso": era5_w.filter(
                    pl.col("time_series_id") == series, pl.col("kind") == "area"
                ).height,
                "primary_union": union_era5_w.height,
            },
            "ens_midday": {
                "neso_all_runs": ens_agreement(frame=stored, kind="area"),
                "neso_same_runs_as_union": ens_agreement(frame=subset, kind="area"),
                "primary_union": ens_agreement(frame=built_union, kind="union"),
            },
            "customers": {
                "counts": dict(customer_rows.group_by("substation_type").len().rows()),
                "distance_to_neso_km": sorted(
                    round(distance_km(shape=region, lat=c["latitude"], lon=c["longitude"]), 1)
                    for c in customer_rows.iter_rows(named=True)
                ),
                "distance_to_primary_union_km": sorted(
                    round(distance_km(shape=union, lat=c["latitude"], lon=c["longitude"]), 1)
                    for c in customer_rows.iter_rows(named=True)
                ),
            },
        }
        geometry[series] = {
            "neso": region,
            "union": union,
            "neso_cells": neso_cells,
            "home": home_cells,
            "point": (row["latitude"], row["longitude"]),
            "customers": customer_rows,
        }
    era5 = area.era5_weighted(era5_w=pl.concat([era5_w, *union_era5_parts]))
    for series, site in k.SITE_OF_SERIES.items():
        mine = era5.filter(pl.col("time_series_id") == series)
        report[site]["era5_midday"] = {
            "neso": era5_agreement(frame=mine, kind="area"),
            "primary_union": era5_agreement(frame=mine, kind="union"),
        }
        report[site]["era5_home_shortwave_against_cams"] = cams_relation(series=series, era5=mine)
    same_points = [
        report[s]["distinct_source_points"]["neso_equals_home"] for s in k.SITE_OF_SERIES.values()
    ]
    correlations = [
        report[s]["ens_midday"]["neso_all_runs"]["shortwave"]["correlation"]
        for s in k.SITE_OF_SERIES.values()
    ]
    report["stop_rule"] = {
        "any_region_on_home_source_points": any(same_points),
        "midday_shortwave_correlations": correlations,
        "all_correlations_above_0.995": all(c > STOP_CORRELATION for c in correlations),
    }
    report["stop_rule"]["fires"] = bool(
        any(same_points) or all(c > STOP_CORRELATION for c in correlations)
    )
    return report, geometry


def outline(*, shape: shapely.Geometry, label: str) -> dict[str, Any]:
    """Return a GeoJSON feature of a simplified polygon with a legend label."""
    simple = shape.simplify(SIMPLIFY_DEG, preserve_topology=True)
    return {
        "type": "Feature",
        "geometry": shapely.geometry.mapping(simple),
        "properties": {"layer": label},
    }


def hexagon(*, cell: int, label: str, weight: float) -> dict[str, Any]:
    """Return a GeoJSON feature of an H3 cell's outline."""
    ring = [(lon, lat) for lat, lon in h3.cell_to_boundary(h3.int_to_str(cell))]
    ring.append(ring[0])
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": {"layer": label, "weight": weight},
    }


def panel(
    *, series: int, geo: dict[str, Any], report: dict[str, Any]
) -> alt.LayerChart | alt.FacetChart:
    """Return one GSP's map: both areas, the weighted ENS cells, the home cell, and the points."""
    site = k.SITE_OF_SERIES[series]
    info = report[site]
    colours = {
        "NESO GSP region (arm A's area)": ocf_theme.BRAND_ORANGE,
        "Union of the Primaries' areas": ocf_theme.DATA_BLUE,
        "ENS cells weighted in arm A": ocf_theme.DATA_SKY,
        "Home cell (arm P, arm R)": ocf_theme.DATA_PURPLE,
        "GSP map point": ocf_theme.TEXT,
        "EHV and HV customers": ocf_theme.DATA_GREEN,
    }
    scale = alt.Scale(domain=list(colours), range=list(colours.values()))
    cells = [
        hexagon(cell=int(r["h3_index"]), label="ENS cells weighted in arm A", weight=r["weight"])
        for r in geo["neso_cells"].iter_rows(named=True)
    ]
    home = [
        hexagon(cell=int(geo["home"]["h3_index"][0]), label="Home cell (arm P, arm R)", weight=1.0)
    ]
    shapes = [
        outline(shape=geo["neso"], label="NESO GSP region (arm A's area)"),
        outline(shape=geo["union"], label="Union of the Primaries' areas"),
    ]
    color = alt.Color(
        "properties.layer:N",
        scale=scale,
        title=None,
        legend=alt.Legend(orient="top", columns=3, labelLimit=0),
    )
    cell_layer = (
        alt.Chart(alt.Data(values=cells))  # ty: ignore[unresolved-attribute]
        .mark_geoshape(filled=False, strokeWidth=0.8)
        .encode(color=color)
        .project(type="mercator")
    )
    shape_layer = (
        alt.Chart(alt.Data(values=shapes))  # ty: ignore[unresolved-attribute]
        .mark_geoshape(filled=False, strokeWidth=2)
        .encode(color=color)
        .project(type="mercator")
    )
    home_layer = (
        alt.Chart(alt.Data(values=home))  # ty: ignore[unresolved-attribute]
        .mark_geoshape(filled=False, strokeWidth=2.5, strokeDash=[4, 2])
        .encode(color=color)
        .project(type="mercator")
    )
    lat, lon = geo["point"]
    dots = pl.concat(
        [
            pl.DataFrame({"latitude": [lat], "longitude": [lon], "layer": ["GSP map point"]}),
            geo["customers"].select("latitude", "longitude", layer=pl.lit("EHV and HV customers")),
        ]
    )
    dot_layer = (
        alt.Chart(alt.Data(values=dots.to_dicts()))  # ty: ignore[unresolved-attribute]
        .mark_circle(size=60, opacity=1, aria=False)
        .encode(
            longitude="longitude:Q",
            latitude="latitude:Q",
            color=alt.Color("layer:N", scale=scale, title=None, legend=None),
        )
        .project(type="mercator")
    )
    km = info["area_km2"]
    points_count = info["distinct_source_points"]
    title = [
        (
            f"Series {series} ({site}): NESO region {km['neso']:.0f} km2,"
            f" Primary union {km['primary_union']:.0f} km2;"
        ),
        (
            f"{len(info['ens_cells']['neso'])} ENS cells on {points_count['neso']} distinct"
            " 0.25-degree points;"
            f" region centroid {info['centroid_to_gsp_km']['neso']:.0f} km from the GSP point"
        ),
    ]
    layered = alt.layer(shape_layer, cell_layer, home_layer, dot_layer)
    return layered.properties(
        width=WIDTH, height=420, title=alt.Title(text=title[0], subtitle=title[1:])
    )


def save(*, chart: alt.TopLevelMixin, out: Path, name: str) -> Path:
    """Write the chart as SVG, optimise it with svgo, and check its size."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "--yes", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
        capture_output=True,
    )
    if path.stat().st_size > 500_000:
        msg = f"{path} is over 500 KB"
        raise k.BuildError(msg)
    return path


def main() -> None:
    """Run the check, write the report and the map, and exit 6 if the stop rule fires."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DOCS)
    parser.add_argument("--every", type=int, default=7)
    args = parser.parse_args()
    report, geometry = describe(every=args.every)
    report["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    report["written_utc"] = datetime.now(tz=UTC).isoformat()
    target = k.experiment_root() / "describe" / "describe.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=1, default=str))
    chart = alt.vconcat(
        *[panel(series=s, geo=geometry[s], report=report) for s in (k.SERIES_28, k.SERIES_27)]
    ).properties(
        title=alt.Title(
            text=(
                "Where arm A reads the weather: each GSP's NESO region, its ENS cells,"
                " and its home cell"
            ),
            subtitle=[
                "Outlines: orange NESO region, blue union of the Primaries' areas,",
                "sky ENS H3 res-5 cells weighted in arm A, dashed purple the home cell.",
                "Dots: GSP point; green EHV and HV customers.",
            ],
        )
    )
    path = save(chart=chart, out=args.out, name="served_area_map")
    print(json.dumps(report, indent=1, default=str))
    print("wrote", target, "and", path, flush=True)
    if report["stop_rule"]["fires"]:
        print("STOP RULE FIRES: do not fit; report the descriptive check", file=sys.stderr)
        sys.exit(k.STOP_RULE_EXIT)
    print("stop rule does not fire", flush=True)


if __name__ == "__main__":
    main()
