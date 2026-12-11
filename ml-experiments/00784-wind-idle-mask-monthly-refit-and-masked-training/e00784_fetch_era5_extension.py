"""Fetch ERA5 hourly wind at the three wind farms' cells for the months after 2026-09-20.

`studies/weather_downloads/fetch_era5_wind.py` stops at `LAST_DATE = (2026, 9)`, and the handover
file that experiment 210 reads ends on 2026-09-20 at 10:00 UTC. This script requests the same four
fields (10 m and 100 m eastward and northward wind) from the Climate Data Store, for the one cell
nearest each farm only, one calendar month per request, from 2026-09-01 to the last day given.
September is requested in full so that its first 20 days overlap the stored file and the values can
be compared: the stored months may have been downloaded as preliminary ERA5T and revised since.

Each month is checkpointed to its own zip and parquet under the experiment's data folder, written
through a `.partial` rename, and a re-run skips the months already on disk. A month that ends
before the last day given must hold every hour, and the script refuses a chunk with a missing hour,
a null, or a NaN. No coordinate is printed or logged: the farms are `W1` to `W3` and the cell is
held as integer quarter-degree indices in memory only.

    uv run --no-sync --with cdsapi --with netCDF4 python \
        ml-experiments/00784-*/e00784_fetch_era5_extension.py --last-day 2026-12-05

Credentials are read by `cdsapi` from `~/.cdsapirc`; nothing is stored here.
"""

import argparse
import json
import logging
import sys
import zipfile
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

import cdsapi  # ty: ignore[import-not-found]  # not a project dependency; run with `uv run --with`
import numpy as np
import polars as pl
import xarray as xr
from studies.pv_dataset import wind_sites
from studies.sources import ERA5_PRODUCT_DIR, ML_EXPERIMENTS_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
_LOG: Final[logging.Logger] = logging.getLogger("e00784_fetch_era5_extension")
for _name in ("cdsapi", "datapi", "ecmwf", "urllib3"):
    logging.getLogger(_name).setLevel(logging.WARNING)  # the request holds the cells' box

OUT_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00784-wind-idle-mask-monthly-refit-and-masked-training" / "era5"
)
CHUNK_DIR: Final[Path] = OUT_DIR / "chunks"
OUTPUT_PATH: Final[Path] = OUT_DIR / "era5_extension.parquet"
STORED_PATH: Final[Path] = ERA5_PRODUCT_DIR / "wind_native_cds.parquet"
FIRST_MONTH: Final[date] = date(2026, 9, 1)
GRID_STEP: Final[float] = 0.25
VARIABLES: Final[dict[str, str]] = {
    "100m_u_component_of_wind": "u100",
    "100m_v_component_of_wind": "v100",
    "10m_u_component_of_wind": "u10",
    "10m_v_component_of_wind": "v10",
}
VALUE_COLUMNS: Final[tuple[str, ...]] = ("u100", "v100", "u10", "v10")
EXPECTED_OVERLAP_ROWS: Final[int] = 3 * (19 * 24 + 11)
"""Three farms times the hours from 2026-09-01 00:00 to 2026-09-20 10:00, the stored hours."""
ERA5T_LAG_DAYS: Final[int] = 6
"""The newest day to request lies this many days before today (ERA5T runs about 5 days late)."""


def centre_cells() -> pl.DataFrame:
    """Return the cell nearest each farm as integer quarter-degree indices.

    Returns:
        One row per farm with `site`, `lat_q`, and `lon_q`. The frame stays in memory.
    """
    sites = wind_sites()
    rows = [
        {
            "site": site,
            "lat_q": round(latitude / GRID_STEP),
            "lon_q": round(longitude / GRID_STEP),
        }
        for site, latitude, longitude in sites.select("site", "latitude", "longitude").iter_rows()
    ]
    return pl.DataFrame(rows)


def month_starts(*, last_day: date) -> list[date]:
    """Return the first day of every calendar month from September 2026 to `last_day`'s month.

    Args:
        last_day: The last day to fetch.

    Returns:
        The month starts, oldest first.
    """
    months = []
    current = FIRST_MONTH
    while current <= last_day:
        months.append(current)
        current = (current.replace(day=28) + timedelta(days=4)).replace(day=1)
    return months


def month_days(*, month: date, last_day: date) -> list[int]:
    """Return the days of `month` to request, up to `last_day`.

    Args:
        month: The first day of the month.
        last_day: The last day to fetch.

    Returns:
        The day numbers, from 1.
    """
    following = (month.replace(day=28) + timedelta(days=4)).replace(day=1)
    end = min(following - timedelta(days=1), last_day)
    return list(range(1, end.day + 1))


def chunk_path(*, month: date, last_day: date, suffix: str) -> Path:
    """Return the checkpoint path of one month, which names the last day of a partial month.

    Args:
        month: The first day of the month.
        last_day: The last day to fetch.
        suffix: The file suffix, with its dot.

    Returns:
        The path under `CHUNK_DIR`.
    """
    days = month_days(month=month, last_day=last_day)
    following = (month.replace(day=28) + timedelta(days=4)).replace(day=1)
    partial = days[-1] != (following - timedelta(days=1)).day
    tag = f"_to{days[-1]:02d}" if partial else ""
    return CHUNK_DIR / f"era5_wind_{month:%Y_%m}{tag}{suffix}"


def fetch_month(*, month: date, last_day: date, cells: pl.DataFrame) -> Path:
    """Download one month to a zip, or return the existing file.

    Args:
        month: The first day of the month.
        last_day: The last day to fetch.
        cells: The cells whose bounding box is requested.

    Returns:
        The path of the zip.
    """
    path = chunk_path(month=month, last_day=last_day, suffix=".zip")
    if path.exists():
        _LOG.info("%s exists, skipping", path.name)
        return path
    lat_q, lon_q = cells["lat_q"].to_list(), cells["lon_q"].to_list()
    request = {
        "product_type": ["reanalysis"],
        "variable": list(VARIABLES),
        "year": [f"{month.year}"],
        "month": [f"{month.month:02d}"],
        "day": [f"{d:02d}" for d in month_days(month=month, last_day=last_day)],
        "time": [f"{h:02d}:00" for h in range(24)],
        "area": [
            max(lat_q) * GRID_STEP,
            min(lon_q) * GRID_STEP,
            min(lat_q) * GRID_STEP,
            max(lon_q) * GRID_STEP,
        ],
        "data_format": "netcdf",
        "download_format": "zip",
    }
    partial = path.with_suffix(".zip.partial")
    cdsapi.Client(quiet=True, progress=False).retrieve(
        "reanalysis-era5-single-levels", request, str(partial)
    )
    partial.rename(path)
    _LOG.info("%s downloaded (%.2f MB)", path.name, path.stat().st_size / 1e6)
    return path


def read_month(*, path: Path, cells: pl.DataFrame) -> pl.DataFrame:
    """Return the farm cells of one downloaded month, one row per farm and hour.

    Args:
        path: The zip that `fetch_month` wrote.
        cells: The cell of each farm.

    Returns:
        A frame with `site`, `time` (UTC), and the four wind columns as Float32.
    """
    frames = []
    scratch = CHUNK_DIR / "_tmp"
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            extracted = Path(archive.extract(name, scratch))
            with xr.open_dataset(extracted) as dataset:
                time_name = "valid_time" if "valid_time" in dataset.coords else "time"
                frame = dataset.to_dataframe().reset_index()
                frames.append(pl.from_pandas(frame.rename(columns={time_name: "time"})))
            extracted.unlink()
    long = frames[0]
    for other in frames[1:]:
        keep = [c for c in other.columns if c in VALUE_COLUMNS]
        long = long.join(
            other.select("time", "latitude", "longitude", *keep),
            on=["time", "latitude", "longitude"],
            how="full",
            coalesce=True,
        )
    long = long.with_columns(
        lat_q=(pl.col("latitude") / GRID_STEP).round().cast(pl.Int64),
        lon_q=(pl.col("longitude") / GRID_STEP).round().cast(pl.Int64),
    )
    return (
        long.join(cells, on=["lat_q", "lon_q"])
        .select(
            "site",
            pl.col("time").dt.cast_time_unit("us").dt.replace_time_zone("UTC"),
            *[pl.col(c).cast(pl.Float32) for c in VALUE_COLUMNS],
        )
        .sort("site", "time")
    )


def check_month(*, frame: pl.DataFrame, month: date, last_day: date) -> None:
    """Raise if a month has a missing hour, a duplicate key, a null, or a NaN.

    Args:
        frame: The rows of one month from `read_month`.
        month: The first day of the month.
        last_day: The last day that was requested.

    Raises:
        ValueError: If the month is not complete and clean.
    """
    expected_hours = 24 * len(month_days(month=month, last_day=last_day))
    sites = frame["site"].n_unique()
    if frame.height != expected_hours * sites or sites != 3:
        msg = (
            f"{month:%Y-%m}: {frame.height} rows for {sites} sites, expected {expected_hours} each"
        )
        raise ValueError(msg)
    first, last = frame.select(
        pl.col("time").min().alias("a"), pl.col("time").max().alias("b")
    ).row(0)
    want_first = datetime(month.year, month.month, 1, tzinfo=UTC)
    want_last = datetime(
        month.year, month.month, month_days(month=month, last_day=last_day)[-1], 23, tzinfo=UTC
    )
    if (first, last) != (want_first, want_last):
        msg = (
            f"{month:%Y-%m}: hours run from {first} to {last}, expected {want_first} to {want_last}"
        )
        raise ValueError(msg)
    if frame.select(pl.struct("site", "time").n_unique()).item() != frame.height:
        msg = f"{month:%Y-%m}: duplicate (site, time) keys"
        raise ValueError(msg)
    bad = frame.select(
        [(pl.col(c).is_null() | pl.col(c).is_nan()).sum() for c in VALUE_COLUMNS]
    ).row(0)
    if any(bad):
        msg = (
            f"{month:%Y-%m}: nulls or NaNs per column {dict(zip(VALUE_COLUMNS, bad, strict=True))}"
        )
        raise ValueError(msg)


def overlap_report(*, extension: pl.DataFrame) -> dict[str, dict[str, float]]:
    """Compare the new September hours with the stored file's.

    Args:
        extension: The combined new rows.

    Returns:
        For each column, the largest absolute difference and the share of hours that differ by more
        than 1e-4 m/s, over the hours that both tables hold.
    """
    stored = (
        pl.read_parquet(STORED_PATH)
        .filter((pl.col("dy") == 0) & (pl.col("dx") == 0))
        .select(
            "site",
            pl.col("time").dt.cast_time_unit("us").dt.replace_time_zone("UTC"),
            *[pl.col(c).alias(f"{c}_stored") for c in VALUE_COLUMNS],
        )
    )
    joined = extension.join(stored, on=["site", "time"], how="inner")
    report: dict[str, dict[str, float]] = {"hours_compared": {"n": float(joined.height)}}
    for column in VALUE_COLUMNS:
        diff = (pl.col(column) - pl.col(f"{column}_stored")).abs()
        largest, share = joined.select(
            diff.max().alias("largest"), (diff > 1e-4).mean().alias("share")
        ).row(0)
        report[column] = {"max_abs_diff": float(largest), "share_over_1e-4": float(share)}
    return report


def main() -> int:
    """Fetch every month, check it, combine them, and write the lineage note.

    Returns:
        The process exit code.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--last-day", type=date.fromisoformat, required=True)
    args = parser.parse_args()
    if args.last_day > datetime.now(tz=UTC).date() - timedelta(days=ERA5T_LAG_DAYS):
        parser.error(f"--last-day must be at least {ERA5T_LAG_DAYS} days before today")
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    cells = centre_cells()
    parts = []
    for month in month_starts(last_day=args.last_day):
        path = fetch_month(month=month, last_day=args.last_day, cells=cells)
        frame = read_month(path=path, cells=cells)
        try:
            check_month(frame=frame, month=month, last_day=args.last_day)
        except ValueError:
            path.unlink()  # a bad download must not be cached
            raise
        checkpoint = chunk_path(month=month, last_day=args.last_day, suffix=".parquet")
        partial_checkpoint = checkpoint.with_suffix(".parquet.partial")
        frame.write_parquet(partial_checkpoint)
        partial_checkpoint.rename(checkpoint)
        parts.append(frame)
    extension = pl.concat(parts).sort("site", "time")
    partial = OUTPUT_PATH.with_suffix(".parquet.partial")
    extension.write_parquet(partial)
    partial.rename(OUTPUT_PATH)
    overlap = overlap_report(extension=extension)
    if overlap["hours_compared"]["n"] != EXPECTED_OVERLAP_ROWS:
        msg = f"{overlap['hours_compared']['n']} overlapping rows, expected {EXPECTED_OVERLAP_ROWS}"
        raise ValueError(msg)
    lineage = {
        "source": "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels",
        "variables": list(VARIABLES),
        "script": "ml-experiments/00784-wind-idle-mask-monthly-refit-and-masked-training/"
        "e00784_fetch_era5_extension.py",
        "fetched_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "first_time": str(extension["time"].min()),
        "last_time": str(extension["time"].max()),
        "rows": extension.height,
        "overlap_with_stored_file": overlap,
        "note": "Months in the last few weeks may be ERA5T (preliminary) and can be revised.",
    }
    (OUT_DIR / "lineage.json").write_text(json.dumps(lineage, indent=2))
    readme = (
        "# ERA5 wind extension for experiment 784\n\n"
        "Hourly ERA5 10 m and 100 m wind at the ERA5 cell nearest each of NGED's three\n"
        "metered wind farms, from 2026-09-01 to the last day in `lineage.json`.\n"
        "Columns: `site` (`W1` to `W3`), `time` (UTC instant; ERA5 winds are instantaneous),\n"
        "`u100`, `v100`, `u10`, `v10` (m/s, Float32). No nulls. The latest weeks may be\n"
        "preliminary ERA5T. `lineage.json` holds the comparison with the stored file on the\n"
        "overlapping hours. Private: never publish.\n"
    )
    (OUT_DIR / "README.md").write_text(readme)
    _LOG.info("wrote %d rows to %s", extension.height, OUTPUT_PATH.name)
    return 0


if __name__ == "__main__":
    np.seterr(all="raise")
    sys.exit(main())
