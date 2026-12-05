"""Experiment 768: build one half-hourly power table per grid supply point from Elexon's GP9 files.

Reads `raw/gp9/GP9_<year>.zip` and `raw/ipd/IPD_<year>.zip` (Elexon open settlement data, flow
CDCA-I030) under the experiment's data folder. Each monthly file holds several settlement runs
for many settlement dates, so the script keeps, for each GSP, settlement date, and period, the row
from the latest run type (DF, RF, R3, R2, R1, SF, II). Writes `gsp_power.parquet` (MW, import
positive) for the GSP groups near NGED's East Midlands area. Run with `DATA_PATH_INTERNAL` set.
"""

import io
import zipfile
from typing import Final

import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

OUT: Final = ML_EXPERIMENTS_DATA_DIR / "00768-gsp-level-shift-drivers-part-1"
KEEP_GROUPS: Final = ("_A", "_B", "_E", "_M")
RUN_RANK: Final = {"RF": 6, "R3": 5, "R2": 4, "R1": 3, "SF": 2, "II": 1, "DF": 7}
COLS: Final = {
    "GSP Group Id": "grp",
    "Settlement Date": "sd",
    "Settlement Run Type": "rt",
    "CDCA Run Number": "run_no",
    "GSP Id": "gsp",
    "Settlement Period": "sp",
    "Meter Volume": "vol",
    "Import/Export Indicator": "ie",
}


def read_member(*, z: zipfile.ZipFile, name: str) -> pl.DataFrame:
    """Return one monthly file reduced to the kept GSP groups, with a run rank and signed MW."""
    df = pl.read_csv(
        io.BytesIO(z.read(name)), columns=list(COLS), schema_overrides={"Settlement Date": pl.Int64}
    ).rename(COLS)
    kept = df.filter(pl.col("grp").is_in(KEEP_GROUPS)).select(
        "gsp",
        "grp",
        sd=pl.col("sd").cast(pl.String).str.to_date("%Y%m%d"),
        sp=pl.col("sp").cast(pl.Int16),
        rank=pl.col("rt").replace_strict(RUN_RANK, return_dtype=pl.Int8),
        run_no=pl.col("run_no").cast(pl.Int32),
        mw=pl.col("vol") * 2.0 * pl.when(pl.col("ie") == "I").then(1.0).otherwise(-1.0),
    )
    # A GSP can have several metered rows in one run (for example several transformers).
    return kept.group_by("gsp", "grp", "sd", "sp", "rank", "run_no").agg(pl.col("mw").sum())


def best_runs(df: pl.DataFrame) -> pl.DataFrame:
    """Keep the latest run for each GSP, settlement date, and period."""
    return df.sort("rank", "run_no", descending=True).unique(
        ["gsp", "sd", "sp"], keep="first", maintain_order=True
    )


def main() -> None:
    """Build `gsp_power.parquet`."""
    parts = []
    for zpath in sorted((OUT / "raw" / "gp9").glob("GP9_*.zip")):
        with zipfile.ZipFile(zpath) as z:
            frames = [read_member(z=z, name=n) for n in sorted(z.namelist())]
        year = best_runs(pl.concat(frames))
        print(zpath.name, year.height, flush=True)
        parts.append(year)
    allp = best_runs(pl.concat(parts))
    # UTC start of settlement period: local midnight instant plus (sp - 1) half-hours.
    out = (
        allp.with_columns(
            midnight=pl.col("sd")
            .cast(pl.Datetime("us"))
            .dt.replace_time_zone("Europe/London")
            .dt.convert_time_zone("UTC")
        )
        .with_columns(time=pl.col("midnight") + pl.duration(minutes=(pl.col("sp") - 1) * 30))
        .select("gsp", "grp", "time", "sd", "sp", "mw", "rank")
        .sort("gsp", "time")
    )
    out.write_parquet(OUT / "gsp_power.parquet")
    print(out.height, out["time"].min(), out["time"].max())
    print(out.group_by("rank").len().sort("rank"))


if __name__ == "__main__":
    main()
