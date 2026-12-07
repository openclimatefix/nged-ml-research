"""Experiment 773: reduce Elexon's GP9 files (flow CDCA-I030) to one row per id and half-hour.

The rows are per GSP id, half-hour, and flow direction (import or export).

Reads the zips that experiment 768 downloaded (`GP9_DIR`), keeps settlement dates from `START`,
and writes `half_hours.parquet` with, for each GSP id and half-hour, the estimate indicator of the
first run (II) and of the latest available run, the type of the latest run, and the latest run's
power. Run with `DATA_PATH_INTERNAL` set, inside a memory-capped scope.
"""

import io
import sys
import zipfile
from pathlib import Path
from typing import Final

import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

E768: Final = ML_EXPERIMENTS_DATA_DIR / "00768-gsp-level-shift-drivers-part-1"
GP9_DIR: Final = E768 / "raw" / "gp9"
OUT_DIR: Final = ML_EXPERIMENTS_DATA_DIR / "00773-gsp-elexon-estimate-survey"
PARTS: Final = OUT_DIR / "parts"
HALF_HOURS: Final = OUT_DIR / "half_hours.parquet"
START: Final = "20211101"
"""First settlement date kept, a month before the five-year window of the survey starts."""
RUN_RANK: Final = {"DF": 7, "RF": 6, "R3": 5, "R2": 4, "R1": 3, "SF": 2, "II": 1}
"""Settlement run types, latest first, ranked as experiment 769 ranks them."""
KEYS: Final = ("gsp", "date", "period")
"""The columns that identify one half-hour of one id."""
COLUMNS: Final = [
    "Settlement Date",
    "Settlement Run Type",
    "CDCA Run Number",
    "GSP Group Id",
    "GSP Id",
    "Settlement Period",
    "Estimate Indicator",
    "Meter Volume",
    "Import/Export Indicator",
]


def reduce_member(*, archive: zipfile.ZipFile, name: str) -> pl.DataFrame:
    """Reduce one monthly CSV to one row per id and half-hour.

    Within one settlement run the files give a half-hour a row in one flow direction only, and a
    later run can flip the direction. So the latest run is chosen once per id and half-hour, over
    both directions, and only that run's rows are summed.

    Args:
        archive: The open yearly zip.
        name: The CSV's name inside the zip.

    Returns:
        Columns `gsp`, `date`, `period`, `group`, `latest_key` (rank times a million plus the
        run number), `latest_rank`, `latest_run_no`, `latest_estimated` (true if any row of the
        latest run is flagged `T`), `latest_mw` (MW, import positive), and `ii_estimated` (null
        where the file holds no II row).
    """
    frame = (
        pl.read_csv(
            io.BytesIO(archive.read(name)),
            columns=COLUMNS,
            schema_overrides={"Settlement Date": pl.String},
        )
        .filter(pl.col("Settlement Date") >= START)
        .select(
            gsp="GSP Id",
            group="GSP Group Id",
            date="Settlement Date",
            period=pl.col("Settlement Period").cast(pl.Int16),
            rank=pl.col("Settlement Run Type").replace_strict(RUN_RANK, return_dtype=pl.Int8),
            run_no=pl.col("CDCA Run Number").cast(pl.Int32),
            estimated=pl.col("Estimate Indicator") == "T",
            # Half-hourly MWh to MW, import positive.
            mw=pl.col("Meter Volume")
            * 2.0
            * pl.when(pl.col("Import/Export Indicator") == "I").then(1.0).otherwise(-1.0),
        )
        .with_columns(
            latest_key=pl.col("rank").cast(pl.Int64) * 1_000_000 + pl.col("run_no").cast(pl.Int64)
        )
    )
    first_run = (
        frame.filter(pl.col("rank") == 1)
        .group_by(*KEYS)
        .agg(ii_estimated=pl.col("estimated").any())
    )
    latest = (
        frame.filter(pl.col("latest_key") == pl.col("latest_key").max().over(*KEYS))
        .group_by(*KEYS)
        .agg(
            group=pl.col("group").min(),
            latest_key=pl.col("latest_key").first(),
            latest_rank=pl.col("rank").first(),
            latest_run_no=pl.col("run_no").first(),
            latest_estimated=pl.col("estimated").any(),
            latest_mw=pl.col("mw").sum(),
        )
    )
    return latest.join(first_run, on=list(KEYS), how="left")


def main() -> None:
    """Write one part per monthly CSV, then combine the parts."""
    PARTS.mkdir(parents=True, exist_ok=True)
    for path in sorted(GP9_DIR.glob("GP9_*.zip")):
        with zipfile.ZipFile(path) as archive:
            for name in sorted(archive.namelist()):
                part = PARTS / f"{Path(name).stem}.parquet"
                if part.exists():
                    continue
                reduce_member(archive=archive, name=name).write_parquet(part)
                print("wrote", part.name, flush=True)
    # Combine: the same half-hour appears in several monthly files (different runs). A single
    # group-by over every part needs more than 8 GB, so combine one calendar quarter at a time.
    quarters = []
    for year in range(2021, 2027):
        for first_month in (1, 4, 7, 10):
            months = [f"{year}{m:02d}" for m in range(first_month, first_month + 3)]
            out = PARTS / f"combined_{year}_{first_month:02d}.parquet.tmp"
            combine_dates(prefixes=months).write_parquet(out)
            quarters.append(out)
    pl.concat([pl.read_parquet(q) for q in quarters]).sort("gsp", "time").write_parquet(HALF_HOURS)
    for out in quarters:
        out.unlink()
    print("rows", pl.scan_parquet(HALF_HOURS).select(pl.len()).collect().item(), file=sys.stderr)


def combine_dates(*, prefixes: list[str]) -> pl.DataFrame:
    """Combine the parts' rows whose settlement date starts with one of `prefixes`.

    Args:
        prefixes: Year-and-month prefixes of the settlement date, such as `202201`.

    Returns:
        One row per id and half-hour, with the columns of `reduce_member` plus `time` (period
        start, UTC).
    """
    return (
        pl.scan_parquet(PARTS / "GP9_*.parquet")
        .filter(pl.col("date").str.slice(0, 6).is_in(prefixes))
        .group_by(*KEYS)
        .agg(
            group=pl.col("group").min(),
            ii_estimated=pl.col("ii_estimated").drop_nulls().first(),
            latest_rank=pl.col("latest_rank").sort_by("latest_key", descending=True).first(),
            latest_run_no=pl.col("latest_run_no").sort_by("latest_key", descending=True).first(),
            latest_estimated=pl.col("latest_estimated")
            .sort_by("latest_key", descending=True)
            .first(),
            latest_mw=pl.col("latest_mw").sort_by("latest_key", descending=True).first(),
        )
        .with_columns(
            time=pl.col("date")
            .str.to_date("%Y%m%d")
            .cast(pl.Datetime("us"))
            .dt.replace_time_zone("Europe/London")
            .dt.convert_time_zone("UTC")
            + pl.duration(minutes=(pl.col("period") - 1) * 30)
        )
        .drop("date", "period")
        .collect()
    )


if __name__ == "__main__":
    main()
