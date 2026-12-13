"""Shared paths, spans, and the ERA5 and CAMS point plan for experiment 789.

Experiment 789 downloads ERA5 hourly fields and 15-minute CAMS irradiance for France from
2015-01-01, so that a pre-training step can read all 8 weather variables that the K1 demand
network reads from the ECMWF ENS forecasts (experiment 779). Nothing here contacts the network.

**The weights are experiment 778's.** `cell_weights.parquet` of experiment 778 holds, for each of
the 13 series (`FR` and the 12 regions by INSEE code), the share of the series' population in each
0.25-degree ERA5 cell. Population weights sum to 1 for each series.
"""

import datetime
import os
from pathlib import Path
from typing import Final

import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

EXPERIMENT_FOLDER: Final[str] = "00789-france-era5-cams-for-pretraining"
DATA_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / EXPERIMENT_FOLDER
ERA5_DIR: Final[Path] = DATA_DIR / "era5"
CAMS_DIR: Final[Path] = DATA_DIR / "cams15"
TABLES_DIR: Final[Path] = DATA_DIR / "tables"  # the file names carry `OUTPUT_SUFFIX`
SCRATCH_DIR: Final[Path] = DATA_DIR / "_scratch"
"""Staging for downloaded archives. On a real disk, never `/tmp`, which is tmpfs."""

EXPERIMENT_778_FOLDER: Final[str] = "00778-national-demand-france-part-1-data-benchmarks-and-gam"
CELL_WEIGHTS_PATH: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / EXPERIMENT_778_FOLDER / "tables" / "cell_weights.parquet"
)
STATIONS_HOURLY_PATH: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / EXPERIMENT_778_FOLDER / "tables" / "stations_hourly.parquet"
)

FIRST_DATE: Final[datetime.date] = datetime.date.fromisoformat(
    os.environ.get("E00789_FIRST_DATE", "2015-01-01")
)
"""The first day downloaded and validated. The environment variable `E00789_FIRST_DATE` sets an
earlier start (the 2012 extension), and then every table and report carries `OUTPUT_SUFFIX`."""
OUTPUT_SUFFIX: Final[str] = "" if FIRST_DATE.year == 2015 else f"_from_{FIRST_DATE.year}"
"""Appended to the name of every table and of the validation folder, so an extended run never
overwrites the 2015 tables."""
LAST_DATE: Final[datetime.date] = datetime.date(2026, 12, 6)
"""The newest day the CDS constraints list for ERA5 single levels on 2026-12-12 (lag of 6 days)."""

AREA_NORTH_WEST_SOUTH_EAST: Final[tuple[float, float, float, float]] = (52.0, -6.0, 41.0, 9.25)
"""The ERA5 request box, (north, west, south, east) in degrees.

Experiment 778's weights cover latitudes 42.25 to 51.0 and longitudes -5.0 to 8.25. The box adds a
margin of about 1 degree on every side, on the 0.25-degree ERA5 grid, so that a later experiment
can read cells next to the weighted ones.
"""
ERA5_LATITUDES: Final[tuple[float, ...]] = tuple(
    AREA_NORTH_WEST_SOUTH_EAST[0] - 0.25 * i for i in range(45)
)
ERA5_LONGITUDES: Final[tuple[float, ...]] = tuple(
    AREA_NORTH_WEST_SOUTH_EAST[1] + 0.25 * i for i in range(62)
)
CELLS_PER_HOUR: Final[int] = len(ERA5_LATITUDES) * len(ERA5_LONGITUDES)

SERIES_IDS: Final[tuple[str, ...]] = (
    "FR",
    "11",
    "24",
    "27",
    "28",
    "32",
    "44",
    "52",
    "53",
    "75",
    "76",
    "84",
    "93",
)
"""France, then the 12 metropolitan regions by INSEE code."""

CAMS_BLOCK_DEGREES: Final[float] = 1.0
"""Side of the blocks that stand for the cells around a CAMS point."""
CAMS_STEP_MINUTES: Final[int] = 15


def scalar(*, frame: pl.DataFrame, expression: pl.Expr) -> float:
    """Return one number computed from `frame`, such as a mean, as a float.

    Args:
        frame: The frame.
        expression: An expression that reduces `frame` to one value.

    Returns:
        The value, or NaN where the expression gives null (an empty or all-null column).
    """
    value = frame.select(expression).item()
    return float("nan") if value is None else float(value)


def load_cell_weights() -> pl.DataFrame:
    """Read experiment 778's cell weights.

    Returns:
        `series_id`, `lat_index`, `lon_index`, `latitude`, `longitude`, and `weight`, one row per
        series and 0.25-degree cell.

    Raises:
        ValueError: If a series' weights do not sum to 1 or a series is missing.
    """
    weights = pl.read_parquet(CELL_WEIGHTS_PATH)
    sums = weights.group_by("series_id").agg(pl.col("weight").sum().alias("total"))
    if set(sums["series_id"]) != set(SERIES_IDS):
        msg = f"series differ from the expected 13: {sorted(sums['series_id'])}"
        raise ValueError(msg)
    if scalar(frame=sums, expression=(pl.col("total") - 1.0).abs().max()) > 1e-6:
        msg = "a series' population weights do not sum to 1"
        raise ValueError(msg)
    return weights


def cams_points(*, weights: pl.DataFrame) -> pl.DataFrame:
    """Reduce the weighted cells to CAMS points, one per 1-degree block that holds any weight.

    A block stands for the cells inside it. Its point is the position of the block's mean cell,
    weighted by the `FR` weights, rounded to 0.01 degree, and its weight for a series is the sum of
    that series' cell weights inside the block, so each series' block weights still sum to 1.

    Args:
        weights: The `load_cell_weights` frame.

    Returns:
        `point_id` (`P001` and so on, by block), `block_latitude`, `block_longitude` (the block's
        south-west corner), `latitude`, `longitude` (the point), and `series_id` and `weight`
        (the block's weight for that series, only where it is above zero).
    """
    blocked = weights.with_columns(
        block_latitude=(pl.col("latitude") / CAMS_BLOCK_DEGREES).floor() * CAMS_BLOCK_DEGREES,
        block_longitude=(pl.col("longitude") / CAMS_BLOCK_DEGREES).floor() * CAMS_BLOCK_DEGREES,
    )
    keys = ["block_latitude", "block_longitude"]
    france = blocked.filter(pl.col("series_id") == "FR")
    positions = france.group_by(keys).agg(
        latitude=((pl.col("latitude") * pl.col("weight")).sum() / pl.col("weight").sum()).round(2),
        longitude=((pl.col("longitude") * pl.col("weight")).sum() / pl.col("weight").sum()).round(
            2
        ),
    )
    block_weights = blocked.group_by("series_id", *keys).agg(pl.col("weight").sum())
    missing = block_weights.join(positions, on=keys, how="anti")
    if missing.height:
        # A regional block with no France weight cannot happen, because FR is the union of cells.
        msg = f"{missing.height} regional blocks have no FR weight"
        raise ValueError(msg)
    ordered = positions.sort(keys).with_row_index("index")
    ordered = ordered.with_columns(
        point_id="P" + (pl.col("index") + 1).cast(pl.String).str.zfill(3)
    )
    return block_weights.join(ordered.drop("index"), on=keys).sort("point_id", "series_id")
