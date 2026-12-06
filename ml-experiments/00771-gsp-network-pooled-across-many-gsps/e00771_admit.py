"""Experiment 771: the GSP admission table (CPU).

Reads the public Elexon GSP power (experiment 768) and NESO's region polygons (experiment 749), and
writes `inputs/admission.parquet`, one row per Elexon identifier, with the admission decision and
its reason. The rule is fixed in the plan, reads only the development window 2022-11-01 to
2026-06-30, and reads no sealed month. Also writes each admitted GSP's region point (the point
inside its polygon nearest the centroid), its H3 resolution-5 cell, its scoring capacity (the 99.5th
percentile of its settled power over the window), and the flag of the 10 neighbours of arm PN.

Usage: python e00771_admit.py
"""

import json
import math

import e00771_common as k
import h3
import polars as pl
from shapely.geometry import shape
from shapely.ops import unary_union


def region_points() -> pl.DataFrame:
    """Return each Elexon identifier's polygon centroid and representative point (degrees)."""
    with k.GSP_REGIONS.open() as handle:
        features = json.load(handle)["features"]
    by_id: dict[str, list] = {}
    for feature in features:
        by_id.setdefault(feature["properties"]["GSPs"], []).append(shape(feature["geometry"]))
    rows = []
    for gsp, shapes in by_id.items():
        union = unary_union(shapes)
        point = union.representative_point()
        centre = union.centroid
        rows.append(
            {
                "gsp": gsp,
                "centroid_lat": centre.y,
                "centroid_lon": centre.x,
                "lat": point.y,
                "lon": point.x,
                "n_polygons": len(shapes),
            }
        )
    return pl.DataFrame(rows)


def power_statistics() -> pl.DataFrame:
    """Return per-GSP quality statistics over the development window and the pre-training window."""
    power = pl.read_parquet(k.GSP_POWER, columns=["gsp", "time", "mw"])
    window = power.filter(
        (pl.col("time") >= k.ADMISSION_START) & (pl.col("time") < k.ADMISSION_END)
    )
    expected = int((k.ADMISSION_END - k.ADMISSION_START).total_seconds() // 1800)
    runs = (
        window.sort("gsp", "time")
        .with_columns(run=(pl.col("mw") != pl.col("mw").shift()).over("gsp").cum_sum().over("gsp"))
        .group_by("gsp", "run")
        .len()
        .group_by("gsp")
        .agg(flat_run=pl.col("len").max())
    )
    stats = (
        window.group_by("gsp")
        .agg(
            n=pl.len(),
            negative_share=(pl.col("mw") < 0).mean(),
            mean_mw=pl.col("mw").mean(),
            p99_mw=pl.col("mw").quantile(0.99),
            scoring_capacity_mw=pl.col("mw").abs().quantile(k.SCORING_CAPACITY_QUANTILE),
        )
        .join(runs, on="gsp", validate="1:1")
        .with_columns(coverage=pl.col("n") / expected)
    )
    early = power.filter(
        (pl.col("time") >= k.PRETRAIN_START) & (pl.col("time") < k.ADMISSION_START)
    )
    early_expected = int((k.ADMISSION_START - k.PRETRAIN_START).total_seconds() // 1800)
    early_runs = (
        early.sort("gsp", "time")
        .with_columns(run=(pl.col("mw") != pl.col("mw").shift()).over("gsp").cum_sum().over("gsp"))
        .group_by("gsp", "run")
        .len()
        .group_by("gsp")
        .agg(early_flat_run=pl.col("len").max())
    )
    early_stats = (
        early.group_by("gsp")
        .agg(
            early_coverage=pl.len() / early_expected, early_negative_share=(pl.col("mw") < 0).mean()
        )
        .join(early_runs, on="gsp", validate="1:1")
    )
    return stats.join(early_stats, on="gsp", how="left", validate="1:1")


def haversine_km(*, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return the great-circle distance in kilometres."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def nged_centres(*, regions: pl.DataFrame) -> list[tuple[float, float]]:
    """Return the region centroids of series 27 and 28 (never printed), from NESO's polygons."""
    out = []
    for ids in (("WALP_1", "WALP_B"), ("BICF_1",)):
        rows = regions.filter(pl.col("gsp").is_in(ids))
        out.append(
            (
                float(rows.select(pl.col("centroid_lat").mean()).item()),
                float(rows.select(pl.col("centroid_lon").mean()).item()),
            )
        )
    return out


def build() -> pl.DataFrame:
    """Return the admission table.

    A GSP whose region has several NESO polygons is not admitted, unless it is one of arm PN's
    neighbours, which stay admitted and are flagged `multi_polygon_neighbour`. The identifier of a
    GSP's ENS summaries (`summary_rank`) is its rank among the GSPs that passed every other check,
    so the summary files built before the polygon rule stay valid.
    """
    regions = region_points()
    table = power_statistics().join(regions, on="gsp", how="left", validate="1:1")
    reasons = (
        pl.when(pl.col("gsp").is_in(list(k.REPLACED_BY_TELEMETRY)))
        .then(pl.lit("replaced by NGED telemetry"))
        .when(pl.col("gsp").str.contains("|", literal=True))
        .then(pl.lit("identifier sums several GSPs"))
        .when(pl.col("lat").is_null())
        .then(pl.lit("no NESO region polygon"))
        .when(pl.col("coverage") < k.MIN_COVERAGE)
        .then(pl.lit("coverage under 99%"))
        .when(pl.col("flat_run") > k.MAX_FLAT_RUN)
        .then(pl.lit("flat run over 48 half-hours"))
        .when(pl.col("negative_share") > k.MAX_NEGATIVE_SHARE)
        .then(pl.lit("negative power over 2% of half-hours (embedded generation)"))
        .when(pl.col("mean_mw") <= k.MIN_MEAN_OVER_P99 * pl.col("p99_mw"))
        .then(pl.lit("mean at or under 10% of the 99th percentile"))
        .otherwise(pl.lit(""))
    )
    table = table.with_columns(reason=reasons)
    table = table.with_columns(
        h3_res_5=pl.struct("lat", "lon").map_elements(
            lambda r: (
                int(h3.str_to_int(h3.latlng_to_cell(r["lat"], r["lon"], 5)))
                if r["lat"] is not None
                else None
            ),
            return_dtype=pl.Int64,
        )
    )
    passed = table.filter(pl.col("reason") == "").sort("gsp")
    near: set[str] = set()
    for lat, lon in nged_centres(regions=regions):
        ranked = sorted(
            (
                haversine_km(lat1=lat, lon1=lon, lat2=r["centroid_lat"], lon2=r["centroid_lon"]),
                r["gsp"],
            )
            for r in passed.iter_rows(named=True)
            if r["gsp"] not in near
        )
        near.update(g for _, g in ranked[: k.N_NEIGHBOURS_EACH])
    ranks = {g: i for i, g in enumerate(passed["gsp"].to_list(), start=1)}
    table = table.with_columns(
        near_nged=pl.col("gsp").is_in(sorted(near)),
        summary_rank=pl.col("gsp").replace_strict(ranks, default=None, return_dtype=pl.Int64),
    )
    several = (pl.col("reason") == "") & (pl.col("n_polygons") > 1)
    table = table.with_columns(
        multi_polygon_neighbour=several & pl.col("near_nged"),
        reason=pl.when(several & ~pl.col("near_nged"))
        .then(pl.lit("several NESO region polygons"))
        .otherwise(pl.col("reason")),
    ).with_columns(admitted=pl.col("reason") == "")
    return table.sort("gsp")


def main() -> None:
    """Write the admission table and print its summary."""
    table = build()
    k.INPUTS.mkdir(parents=True, exist_ok=True)
    table.write_parquet(k.ADMISSION_TABLE)
    import e00771_control as control

    control.write_upstream_stamp(name="admission")
    admitted = table.filter(pl.col("admitted"))
    print(
        f"admitted {admitted.height} of {table.height}; "
        f"near NGED GSPs: {admitted['near_nged'].sum()}"
    )
    print(
        table.filter(~pl.col("admitted")).select(
            "gsp", "reason", "coverage", "flat_run", "negative_share"
        )
    )
    late = admitted.filter(
        (pl.col("early_coverage") < k.MIN_COVERAGE)
        | (pl.col("early_flat_run") > k.MAX_FLAT_RUN)
        | (pl.col("early_negative_share") > k.MAX_NEGATIVE_SHARE)
    )
    print(
        f"admitted GSPs failing the 2019-09 to 2022-10 checks (enter stage 1 later): {late.height}"
    )
    print(late.select("gsp", "early_coverage", "early_flat_run", "early_negative_share"))


if __name__ == "__main__":
    main()
