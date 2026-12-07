"""Experiment 769: join NGED's series 27 (Walpole) and 28 (Bicker Fen) to Elexon's GSP flows.

Reads experiment 768's `gsp_power.parquet` (Elexon flow CDCA-I030, MW, import positive, latest
settlement run per half-hour, stamped at the period start) and NGED's series 27 and 28 (stamped at
the period end). Both are put on the period-end stamp. Series 27 is compared with the sum of
`WALP_1` and `WALP_B`, and series 28 with `BICF_1`. Experiment 768's table drops the estimate
indicator of flow CDCA-I030 and every run but the latest, so `all_runs` reads both from experiment
768's raw GP9 files. Run with `DATA_PATH_INTERNAL` set.
"""

import io
import zipfile
from datetime import datetime, timedelta
from typing import Final

import polars as pl
from studies.power import scan_power
from studies.sources import ML_EXPERIMENTS_DATA_DIR

E768: Final = ML_EXPERIMENTS_DATA_DIR / "00768-gsp-level-shift-drivers-part-1"
SOURCE: Final = E768 / "gsp_power.parquet"
GP9_DIR: Final = E768 / "raw" / "gp9"
"""Elexon's open GP9 files (flow CDCA-I030), one zip per year, which experiment 768 downloaded."""
RUNS: Final = (
    ML_EXPERIMENTS_DATA_DIR / "00769-walpole-series-27-step-versus-elexon" / "gp9_runs.parquet"
)
"""Cache of `all_runs`, written on the first call."""
RUN_RANK: Final = {"DF": 7, "RF": 6, "R3": 5, "R2": 4, "R1": 3, "SF": 2, "II": 1}
"""Settlement run types, latest first, ranked as experiment 768 ranks them."""
WALPOLE_SERIES_ID: Final = 27
BICKER_FEN_SERIES_ID: Final = 28
ELEXON_IDS: Final[dict[int, tuple[str, ...]]] = {
    WALPOLE_SERIES_ID: ("WALP_1", "WALP_B"),
    BICKER_FEN_SERIES_ID: ("BICF_1",),
}
"""The Elexon GSP ids whose summed flow is compared with each NGED series."""
GSP_NAMES: Final[dict[int, str]] = {
    WALPOLE_SERIES_ID: "Walpole",
    BICKER_FEN_SERIES_ID: "Bicker Fen",
}
RUN_NAMES: Final = {
    7: "DF",
    6: "RF",
    5: "R3",
    4: "R2",
    3: "R1",
    2: "SF (initial settlement)",
    1: "II (interim information)",
}
"""Elexon settlement run type of each rank that experiment 768 stores."""


def all_runs() -> pl.DataFrame:
    """Return every settlement run's value of the Walpole and Bicker Fen ids from the GP9 files.

    Flow CDCA-I030 marks each half-hour's meter volume `T` in its estimate indicator where Elexon's
    Central Data Collection Agent estimated the volume, and `F` where the volume is metered. The
    table is cached in `RUNS` on the first call.

    Returns:
        One row per id, half-hour, and run: `gsp`, `time` (period end, UTC), `run` (type),
        `rank` (as in `RUN_RANK`), `run_no`, `mw` (import positive), and `estimated`.
    """
    if RUNS.exists():
        return pl.read_parquet(RUNS)
    ids = [i for group in ELEXON_IDS.values() for i in group]
    columns = [
        "Settlement Date",
        "Settlement Run Type",
        "CDCA Run Number",
        "GSP Id",
        "Settlement Period",
        "Estimate Indicator",
        "Meter Volume",
        "Import/Export Indicator",
    ]
    frames = []
    for path in sorted(GP9_DIR.glob("GP9_*.zip")):
        with zipfile.ZipFile(path) as archive:
            frames.extend(
                pl.read_csv(
                    io.BytesIO(archive.read(name)),
                    columns=columns,
                    schema_overrides={"Settlement Date": pl.String},
                ).filter(pl.col("GSP Id").is_in(ids))
                for name in sorted(archive.namelist())
            )
    runs = (
        pl.concat(frames)
        .select(
            gsp="GSP Id",
            # Period end in UTC: local midnight of the settlement date plus the period's half-hours.
            time=pl.col("Settlement Date")
            .str.to_date("%Y%m%d")
            .cast(pl.Datetime("us"))
            .dt.replace_time_zone("Europe/London")
            .dt.convert_time_zone("UTC")
            + pl.duration(minutes=pl.col("Settlement Period") * 30),
            run="Settlement Run Type",
            rank=pl.col("Settlement Run Type").replace_strict(RUN_RANK, return_dtype=pl.Int8),
            run_no="CDCA Run Number",
            # Half-hourly MWh to MW, as experiment 768 converts it.
            mw=pl.col("Meter Volume")
            * 2.0
            * pl.when(pl.col("Import/Export Indicator") == "I").then(1.0).otherwise(-1.0),
            estimated=pl.col("Estimate Indicator") == "T",
        )
        .sort("gsp", "time", "rank", "run_no")
    )
    RUNS.parent.mkdir(parents=True, exist_ok=True)
    runs.write_parquet(RUNS)
    return runs


def estimate_flags() -> pl.DataFrame:
    """Return Elexon's estimate indicator of the latest run for each half-hour of each id.

    The latest run is chosen the way experiment 768 chooses it (run type, then run number), so each
    flag belongs to the value in `gsp_power.parquet`.

    Returns:
        One row per id and half-hour: `gsp`, `time` (period end, UTC), and `estimated`.
    """
    return (
        all_runs()
        .sort("rank", "run_no", descending=True)
        .unique(["gsp", "time"], keep="first")
        .select("gsp", "time", "estimated")
        .sort("gsp", "time")
    )


def estimated_spells(*, gsp: str, min_hours: float = 0.0) -> list[tuple[datetime, datetime]]:
    """Return each run of consecutive half-hours whose volume Elexon estimated for `gsp`.

    Args:
        gsp: The Elexon GSP id, such as `WALP_1`.
        min_hours: The shortest run returned, in hours.

    Returns:
        The start of the first half-hour and the end of the last half-hour of each run, in UTC and
        in time order.
    """
    runs = (
        estimate_flags()
        .filter(pl.col("gsp") == gsp, pl.col("estimated"))
        .sort("time")
        .with_columns(
            run=(pl.col("time").diff() != timedelta(minutes=30)).fill_null(True).cum_sum()
        )
        .group_by("run")
        .agg(start=pl.col("time").min() - timedelta(minutes=30), end=pl.col("time").max())
        .filter(pl.col("end") - pl.col("start") >= timedelta(hours=min_hours))
        .sort("start")
    )
    return list(zip(runs["start"], runs["end"], strict=True))


def half_hourly() -> pl.DataFrame:
    """Return one row per half-hour of `nged`, `walp_1`, `walp_b`, `elexon_sum`, `run`, and flags.

    The Elexon columns are null unless both ids have a reading. The `time` column is the period end
    in UTC. `run` is the earlier (less settled) run type of the two ids. `walp_1_estimated` and
    `walp_b_estimated` are true where Elexon estimated that id's half-hour (see `estimate_flags`).
    """
    pub = (
        pl.read_parquet(SOURCE)
        .filter(pl.col("gsp").is_in(ELEXON_IDS[WALPOLE_SERIES_ID]))
        .select(time=pl.col("time") + timedelta(minutes=30), gsp="gsp", mw="mw", rank="rank")
        .pivot(on="gsp", index=["time"], values=["mw", "rank"])
        .rename({"mw_WALP_1": "walp_1", "mw_WALP_B": "walp_b"})
        .with_columns(
            elexon_sum=pl.col("walp_1") + pl.col("walp_b"),
            run=pl.min_horizontal("rank_WALP_1", "rank_WALP_B").replace_strict(
                RUN_NAMES, return_dtype=pl.String
            ),
        )
        .drop("rank_WALP_1", "rank_WALP_B")
    )
    nged = (
        scan_power()
        .filter(pl.col("time_series_id") == WALPOLE_SERIES_ID)
        .select("time", nged="power")
        .collect()
    )
    flags = (
        estimate_flags()
        .filter(pl.col("gsp").is_in(ELEXON_IDS[WALPOLE_SERIES_ID]))
        .pivot(on="gsp", index="time", values="estimated")
        .rename({"WALP_1": "walp_1_estimated", "WALP_B": "walp_b_estimated"})
    )
    return (
        nged.join(pub, on="time", how="full", coalesce=True)
        .join(flags, on="time", how="left")
        .sort("time")
    )


def paired(*, series_id: int) -> pl.DataFrame:
    """Return the half-hours where NGED's series and its Elexon flow both have a reading.

    Columns: `time` (period end, UTC), `nged`, `elexon` (sum of the ids in `ELEXON_IDS`, MW,
    import positive), `diff` (`nged` minus `elexon`), and `estimated` (true where Elexon estimated
    the half-hour of any of the ids).
    """
    ids = ELEXON_IDS[series_id]
    pub = (
        pl.read_parquet(SOURCE)
        .filter(pl.col("gsp").is_in(ids))
        .group_by("time")
        .agg(elexon=pl.col("mw").sum(), n=pl.len())
        .filter(pl.col("n") == len(ids))
        .select(time=pl.col("time") + timedelta(minutes=30), elexon="elexon")
    )
    nged = (
        scan_power()
        .filter(pl.col("time_series_id") == series_id)
        .select("time", nged=pl.col("power").cast(pl.Float64))
        .collect()
    )
    flags = (
        estimate_flags()
        .filter(pl.col("gsp").is_in(ids))
        .group_by("time")
        .agg(estimated=pl.col("estimated").any())
    )
    return (
        nged.join(pub, on="time", how="inner")
        .drop_nulls()
        .join(flags, on="time", how="left")
        .with_columns(
            diff=pl.col("nged") - pl.col("elexon"), estimated=pl.col("estimated").fill_null(False)
        )
        .sort("time")
    )
