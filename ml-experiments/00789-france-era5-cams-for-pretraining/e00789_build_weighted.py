r"""Build the population-weighted ERA5 and CAMS series for France and its 12 regions.

Experiment 789 stores the cropped ERA5 fields (`e00789_fetch_era5.py`) and the 15-minute CAMS point
files (`e00789_fetch_cams15.py`). This script averages them with experiment 778's population
weights, the same weights that experiment 778 applies to the ECMWF ENS cells, so a pre-training
step reads the same areas that the forecast step reads.

**ERA5 output, `tables/era5_population_weighted.parquet`.** One row per series and hour:
`series_id`, `time` (UTC; instantaneous fields are at the stamp, accumulated fields cover the hour
ending at the stamp), `t2m_k`, `d2m_k`, `u10_m_s`, `v10_m_s`, `tcc`, `ssrd_w_m2`, `strd_w_m2`,
`tp_mm`, `t925_k`, `inversion_k` (`t925_k` minus `t2m_k`), and `expver_instant` (the ERA5 release of
the hour's 2 m temperature: `0001` final, `0005` preliminary ERA5T). Each value is the
weighted mean over the series' cells, `sum(weight * value)`, because the weights sum to 1.

**CAMS output, `tables/cams15_population_weighted.parquet`.** One row per series and 15-minute
step: `series_id`, `time` (UTC, the end of the step), the six irradiance fluxes in W per square
metre, `reliability` (weighted), and `weight_present` (the share of the series' weight that had a
value; the flux columns divide by it, so a point missing at one step does not pull a flux to zero).

    PYTHONPATH=studies/weather_downloads:ml-experiments/00789-france-era5-cams-for-pretraining \\
      uv run --no-sync python \\
      ml-experiments/00789-france-era5-cams-for-pretraining/e00789_build_weighted.py \\
      [--era5-only | --cams-only]
"""

import argparse
import logging
from pathlib import Path
from typing import Final

import e00789_common as common
import e00789_fetch_cams15 as cams
import e00789_fetch_era5 as era5
import polars as pl

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
_LOG: Final[logging.Logger] = logging.getLogger("e00789_build_weighted")

ERA5_OUTPUT: Final[Path] = (
    common.TABLES_DIR / f"era5_population_weighted{common.OUTPUT_SUFFIX}.parquet"
)
CAMS_OUTPUT: Final[Path] = (
    common.TABLES_DIR / f"cams15_population_weighted{common.OUTPUT_SUFFIX}.parquet"
)
J_PER_M2_TO_W_PER_M2: Final[float] = 1 / 3600
"""ERA5's hourly accumulations are J per square metre over the hour; divided by 3,600 s, W/m²."""
M_TO_MM: Final[float] = 1000.0
NATIVE_NAMES: Final[dict[str, str]] = {
    "t2m": "t2m_k",
    "d2m": "d2m_k",
    "u10": "u10_m_s",
    "v10": "v10_m_s",
    "tcc": "tcc",
    "ssrd": "ssrd_w_m2",
    "strd": "strd_w_m2",
    "tp": "tp_mm",
    "t925": "t925_k",
}
SCALE: Final[dict[str, float]] = {
    "ssrd": J_PER_M2_TO_W_PER_M2,
    "strd": J_PER_M2_TO_W_PER_M2,
    "tp": M_TO_MM,
}


def _weighted_chunk(*, path: Path, weights: pl.DataFrame, variable: str) -> pl.DataFrame:
    """Return the weighted mean of one variable's chunk file, per series and hour."""
    chunk = pl.read_parquet(path)
    joined = chunk.join(weights, on=["latitude", "longitude"], how="inner")
    cells_used = joined.select("latitude", "longitude").unique().height
    if cells_used != weights.select("latitude", "longitude").unique().height:
        msg = f"{path.name}: {cells_used} weighted cells found in the chunk"
        raise ValueError(msg)
    out = joined.group_by("series_id", "time").agg(
        (pl.col("value").cast(pl.Float64) * pl.col("weight")).sum().alias("value"),
        pl.col("weight").sum().alias("weight_sum"),
        pl.col("expver").first().alias("expver"),
    )
    bad = out.filter((pl.col("weight_sum") - 1.0).abs() > 1e-6)
    if bad.height:
        msg = f"{path.name}: {bad.height} series-hours whose weights do not sum to 1"
        raise ValueError(msg)
    scale = SCALE.get(variable, 1.0)
    return out.select("series_id", "time", pl.col("value") * scale, "expver").rename(
        {"value": NATIVE_NAMES[variable]}
    )


def build_era5() -> None:
    """Write the population-weighted ERA5 table."""
    weights = common.load_cell_weights().select("series_id", "latitude", "longitude", "weight")
    tables: dict[str, pl.DataFrame] = {}
    for variable in NATIVE_NAMES:
        paths = sorted((era5.CHUNK_DIR / variable).glob("*.parquet"))
        if not paths:
            msg = f"no chunk files for {variable}"
            raise FileNotFoundError(msg)
        tables[variable] = pl.concat(
            [_weighted_chunk(path=p, weights=weights, variable=variable) for p in paths]
        ).sort("series_id", "time")
        duplicated = tables[variable].select(pl.struct("series_id", "time").is_duplicated().sum())
        if duplicated.item():
            msg = (
                f"{variable}: {duplicated.item()} duplicated series-hours; overlapping chunk files?"
            )
            raise ValueError(msg)
        _LOG.info("%s: %d rows from %d chunk files", variable, tables[variable].height, len(paths))
    table = tables["t2m"].rename({"expver": "expver_instant"})
    for variable, frame in tables.items():
        if variable == "t2m":
            continue
        table = table.join(
            frame.drop("expver"), on=["series_id", "time"], how="full", coalesce=True
        )
    table = table.with_columns(inversion_k=pl.col("t925_k") - pl.col("t2m_k")).sort(
        "series_id", "time"
    )
    common.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    partial = ERA5_OUTPUT.with_suffix(".parquet.partial")
    table.write_parquet(partial, compression="zstd")
    partial.rename(ERA5_OUTPUT)
    _LOG.info("wrote %s: %d rows", ERA5_OUTPUT.name, table.height)


def build_cams() -> None:
    """Write the per-point Parquet files and the population-weighted CAMS table.

    The weighting runs one calendar year at a time, so the join of the points with their series
    weights stays small.
    """
    points = common.cams_points(weights=common.load_cell_weights())
    cams.POINT_DIR.mkdir(parents=True, exist_ok=True)
    for point_id in sorted(points["point_id"].unique()):
        parts = [
            cams.read_chunk(path=cams.PointChunk(point_id, 0.0, 0.0, first, last).path)
            for first, last in cams.date_chunks()
        ]
        frame = pl.concat(parts).sort("time").with_columns(point_id=pl.lit(point_id))
        duplicated = frame["time"].is_duplicated().sum()
        if duplicated:
            msg = f"{point_id}: {duplicated} duplicated 15-minute stamps"
            raise ValueError(msg)
        frame.write_parquet(cams.POINT_DIR / f"{point_id}.parquet", compression="zstd")
    lazy = pl.scan_parquet(cams.POINT_DIR / "*.parquet")
    flux = [c for c in lazy.collect_schema().names() if c.endswith("_w_m2")] + ["reliability"]
    weights = points.select("point_id", "series_id", "weight").lazy()
    yearly: list[pl.DataFrame] = []
    for year in range(common.FIRST_DATE.year, common.LAST_DATE.year + 1):
        in_year = lazy.filter(
            (pl.col("time") > pl.datetime(year, 1, 1, time_zone="UTC"))
            & (pl.col("time") <= pl.datetime(year + 1, 1, 1, time_zone="UTC"))
        )
        joined = in_year.join(weights, on="point_id")
        yearly.append(
            joined.group_by("series_id", "time")
            .agg(
                *[
                    (
                        (pl.col(c) * pl.col("weight")).sum()
                        / pl.col("weight").filter(pl.col(c).is_not_null()).sum()
                    ).alias(c)
                    for c in flux
                ],
                pl.col("weight")
                .filter(pl.col("ghi_w_m2").is_not_null())
                .sum()
                .alias("weight_present"),
            )
            .collect()
        )
        _LOG.info("CAMS weighted %d", year)
    table = pl.concat(yearly).sort("series_id", "time")
    common.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    partial = CAMS_OUTPUT.with_suffix(".parquet.partial")
    table.write_parquet(partial, compression="zstd")
    partial.rename(CAMS_OUTPUT)
    _LOG.info("wrote %s: %d rows", CAMS_OUTPUT.name, table.height)


def main() -> None:
    """Parse the command line and build the requested tables."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--era5-only", action="store_true")
    group.add_argument("--cams-only", action="store_true")
    args = parser.parse_args()
    if not args.cams_only:
        build_era5()
    if not args.era5_only:
        build_cams()


if __name__ == "__main__":
    main()
