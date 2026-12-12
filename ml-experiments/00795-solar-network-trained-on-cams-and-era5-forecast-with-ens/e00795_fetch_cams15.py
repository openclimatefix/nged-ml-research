"""Download 15-minute CAMS irradiance at the six solar farms for 2026-07-01 to 2026-11-30.

Experiment 795 (a solar network trained on CAMS and ERA5 and forecasting with ENS) needs 15-minute
CAMS irradiance after the end of the shared 15-minute file, which stops at 2026-07-01 00:00 UTC.
This wrapper reuses the request body, the CSV parser, the stripping of the service's location header
lines, and the retry and download helpers of experiment 744's
`e00744_fetch_cams15.py`, and sends one request per farm for the whole extension.

**The wrapper never writes to the shared `fifteen_minute/` folder.** Experiment 744's module names
its output folder in module globals, so this wrapper points `RAW_DIR` at the experiment's own folder
before any request, and writes the combined parquet, `lineage.json`, and `README.md` there.

**No coordinate and no series identifier reaches a log line or a written file.** Rows are keyed by
the anonymous farm label `A` to `F`.

    Run it with `.venv/bin/python`, with `PYTHONPATH` set to `studies/weather_downloads`,
    `studies/stage1_pilot`, the experiment 744 folder, and this folder.
"""

import argparse
import concurrent.futures
import datetime
import logging
import sys
import time
from pathlib import Path
from typing import Final

import e00744_fetch_cams15 as base  # ty: ignore[unresolved-import]
import polars as pl
from lineage import write_lineage_note, write_readme  # ty: ignore[unresolved-import]
from studies.sources import ML_EXPERIMENTS_DATA_DIR

logger: Final[logging.Logger] = logging.getLogger("e00795_fetch_cams15")

SLUG: Final[str] = "00795-solar-network-trained-on-cams-and-era5-forecast-with-ens"
SCRIPT_PATH: Final[str] = f"ml-experiments/{SLUG}/e00795_fetch_cams15.py"
OUTPUT_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG / "inputs" / "cams15_extension"
RAW_DIR: Final[Path] = OUTPUT_DIR / "raw"
OUTPUT_PATH: Final[Path] = OUTPUT_DIR / "cams_fifteen_minute_extension.parquet"
FIRST_DATE: Final[datetime.date] = datetime.date(2026, 7, 1)
LAST_DATE: Final[datetime.date] = datetime.date(2026, 11, 30)
MAX_CONCURRENT_REQUESTS: Final[int] = 3

base.RAW_DIR = RAW_DIR  # every helper of experiment 744 reads this global at call time


def build_chunks() -> list[base.PointChunk]:
    """Return one chunk per farm covering the whole extension, in label order."""
    points = base.load_points().filter(pl.col("site").is_in(sorted(base.FARM_LABELS)))
    if points.height != len(base.FARM_LABELS):
        msg = "expected exactly the six farm points"
        raise SystemExit(msg)
    return [
        base.PointChunk(
            site=str(row["site"]),
            latitude=float(row["latitude"]),
            longitude=float(row["longitude"]),
            first=FIRST_DATE,
            last=LAST_DATE,
        )
        for row in points.sort("site").to_dicts()
    ]


def write_notes(*, frame: pl.DataFrame, chunks: list[base.PointChunk], seconds: float) -> None:
    """Write `lineage.json` and `README.md` from the written frame. No location is written."""
    null_counts = {
        column: frame[column].null_count() + int(frame[column].is_nan().sum())
        for column in (*base.OUTPUT_COLUMNS, "reliability")
    }
    gaps = base.chunk_row_gaps(frame=frame, chunks=chunks)
    first_time, last_time = frame["time"].min(), frame["time"].max()
    write_lineage_note(
        product_dir=OUTPUT_DIR,
        source_address=base.hourly.ADS_URL,
        request_description=(
            f"{base.hourly.DATASET}, observed-cloud sky type, 15-minute step, universal time, CSV, "
            f"one request per farm for {FIRST_DATE} to {LAST_DATE}"
        ),
        variables=["ghi", "bhi", "dhi", "clear_sky_ghi", "reliability"],
        extra={
            "dataset": base.hourly.DATASET,
            "script": SCRIPT_PATH,
            "git_commit": base._git_commit(),  # the helper is experiment 744's
            "points": frame["site"].n_unique(),
            "chunks": len(chunks),
            "rows": frame.height,
            "expected_rows": sum(base.expected_rows(chunk=chunk) for chunk in chunks),
            "first_time_utc": first_time,
            "last_time_utc": last_time,
            "fetch_and_combine_seconds": round(seconds),
            "null_or_nan_counts": null_counts,
            "chunks_with_row_count_gap": gaps,
            "unit_conversion": "Wh m-2 per 15-minute step multiplied by 4 to give W m-2",
        },
    )
    dtypes = {name: str(dtype) for name, dtype in frame.schema.items()}
    write_readme(
        product_dir=OUTPUT_DIR,
        product_name="CAMS solar radiation time-series at 15 minutes, 6 farms, 2026-07-01 onwards",
        source_web_page=base.hourly.SOURCE_WEB_PAGE,
        script_path=SCRIPT_PATH,
        lineage_filenames=["lineage.json"],
        columns={
            "site": f"Anonymous farm label `A` to `F`. `{dtypes['site']}`.",
            "time": f"The END of the 15 minutes each value averages over, from {first_time} to "
            f"{last_time}. `{dtypes['time']}`.",
            "ghi_w_m2": f"Global horizontal irradiance, W/m². `{dtypes['ghi_w_m2']}`.",
            "bhi_w_m2": f"Beam horizontal irradiance, W/m². `{dtypes['bhi_w_m2']}`.",
            "dhi_direct_w_m2": "Diffuse horizontal irradiance, W/m². "
            f"`{dtypes['dhi_direct_w_m2']}`.",
            "clear_sky_ghi_w_m2": "The service's clear-sky global horizontal irradiance, W/m². "
            f"`{dtypes['clear_sky_ghi_w_m2']}`.",
            "reliability": f"The service's reliability flag. `{dtypes['reliability']}`.",
        },
        missing_value_convention=(
            "The service's missing-value marker `nan` and any negative flux are written as null. "
            f"Null or NaN count per column: {null_counts}. Chunks whose row count differs from one "
            f"row per 15 minutes: {gaps or 'none'}."
        ),
        gotchas=[
            (
                "Irradiation is published in Wh/m² per 15 minutes and multiplied by 4 to give "
                "W/m², as in the shared 15-minute file."
            ),
            (
                "The files continue the shared 15-minute file, which stops at 2026-07-01 00:00 "
                "UTC; the first row here is 2026-07-01 00:15 UTC."
            ),
        ],
        external_docs={
            "CAMS solar radiation time-series (Atmosphere Data Store)": base.hourly.SOURCE_WEB_PAGE,
        },
    )


def main() -> int:
    """Fetch the six farms' extension, then write the parquet, `lineage.json`, and `README.md`."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", maxsplit=1)[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="List the requests and stop.")
    mode.add_argument("--first-only", action="store_true", help="Fetch and measure one farm.")
    args = parser.parse_args()
    started = time.monotonic()
    chunks = build_chunks()
    if args.dry_run:
        for chunk in chunks:
            state = (
                "skip" if base.hourly.is_downloaded(path=base.csv_path(chunk=chunk)) else "request"
            )
            logger.info("%s %s %s/%s", state, chunk.site, chunk.first, chunk.last)
        return 0
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if args.first_only:
        base.measure_first(chunk=chunks[0], n_chunks=len(chunks))
        return 0
    failed: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_REQUESTS) as pool:
        futures = {pool.submit(base.fetch_one, chunk=chunk): chunk for chunk in chunks}
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except RuntimeError:
                failed.append(futures[future].site)
    if failed:
        logger.error("farms failed; re-run to retry them: %s", failed)
        return 1
    frame = pl.concat([base.read_one(chunk=chunk) for chunk in chunks]).sort("site", "time")
    duplicates = frame.height - frame.unique(subset=["site", "time"]).height
    if duplicates:
        msg = f"{duplicates} duplicate (site, time) rows"
        raise RuntimeError(msg)
    partial = OUTPUT_PATH.with_suffix(".parquet.partial")
    frame.write_parquet(partial)
    partial.rename(OUTPUT_PATH)
    write_notes(frame=frame, chunks=chunks, seconds=time.monotonic() - started)
    logger.info("wrote %d rows, %s to %s", frame.height, frame["time"].min(), frame["time"].max())
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.exit(main())
