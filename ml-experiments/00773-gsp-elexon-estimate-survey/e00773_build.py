"""Experiment 773: reduce Elexon's GP9 files (flow CDCA-I030) to one row per GSP id and half-hour.

Reads the zips that experiment 768 downloaded (`GP9_DIR`), keeps settlement dates from `START`,
and writes `half_hours.parquet` with, for each GSP id and half-hour, the estimate indicator of the
first run (II) and of the latest available run, and the type of the latest run. Run with
`DATA_PATH_INTERNAL` set, inside a memory-capped scope.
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
COLUMNS: Final = [
    "Settlement Date",
    "Settlement Run Type",
    "CDCA Run Number",
    "GSP Group Id",
    "GSP Id",
    "Settlement Period",
    "Estimate Indicator",
]


def reduce_member(*, archive: zipfile.ZipFile, name: str) -> pl.DataFrame:
    """Reduce one monthly CSV to one row per id and half-hour.

    Args:
        archive: The open yearly zip.
        name: The CSV's name inside the zip.

    Returns:
        Columns `gsp`, `group`, `date`, `period`, `ii_estimated` (null where the file holds no II
        row), `latest_rank`, `latest_run_no`, and `latest_estimated`.
    """
    frame = pl.read_csv(
        io.BytesIO(archive.read(name)),
        columns=COLUMNS,
        schema_overrides={"Settlement Date": pl.String},
    ).filter(pl.col("Settlement Date") >= START)
    return (
        frame.select(
            gsp="GSP Id",
            group="GSP Group Id",
            date="Settlement Date",
            period=pl.col("Settlement Period").cast(pl.Int16),
            rank=pl.col("Settlement Run Type").replace_strict(RUN_RANK, return_dtype=pl.Int8),
            run_no=pl.col("CDCA Run Number").cast(pl.Int32),
            estimated=pl.col("Estimate Indicator") == "T",
        )
        .sort("rank", "run_no", descending=True)
        .group_by("gsp", "group", "date", "period")
        .agg(
            ii_estimated=pl.col("estimated").filter(pl.col("rank") == 1).first(),
            latest_rank=pl.col("rank").first(),
            latest_run_no=pl.col("run_no").first(),
            latest_estimated=pl.col("estimated").first(),
        )
    )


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
                print("wrote", part.name, flush=True)  # noqa: T201
    # Combine: the same half-hour appears in several monthly files (different runs).
    combined = (
        pl.scan_parquet(PARTS / "*.parquet")
        .sort("latest_rank", "latest_run_no", descending=True)
        .group_by("gsp", "group", "date", "period")
        .agg(
            ii_estimated=pl.col("ii_estimated").drop_nulls().first(),
            latest_rank=pl.col("latest_rank").first(),
            latest_run_no=pl.col("latest_run_no").first(),
            latest_estimated=pl.col("latest_estimated").first(),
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
        .sort("gsp", "time")
    )
    combined.sink_parquet(HALF_HOURS)
    print("rows", pl.scan_parquet(HALF_HOURS).select(pl.len()).collect().item(), file=sys.stderr)  # noqa: T201


if __name__ == "__main__":
    main()
