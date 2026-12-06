"""Experiment 769: join NGED's series 27 (Walpole) to Elexon's `WALP_1` and `WALP_B` flows.

Reads experiment 768's `gsp_power.parquet` (Elexon flow CDCA-I030, MW, import positive, latest
settlement run per half-hour, stamped at the period start) and NGED's series 27 (stamped at the
period end). Both are put on the period-end stamp. Run with `DATA_PATH_INTERNAL` set.
"""

from datetime import timedelta
from typing import Final

import polars as pl
from studies.power import scan_power
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SOURCE: Final = (
    ML_EXPERIMENTS_DATA_DIR / "00768-gsp-level-shift-drivers-part-1" / "gsp_power.parquet"
)
WALPOLE_SERIES_ID: Final = 27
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


def half_hourly() -> pl.DataFrame:
    """Return one row per half-hour with `nged`, `walp_1`, `walp_b`, `elexon_sum`, and `run`.

    The Elexon columns are null unless both ids have a reading. The `time` column is the period end
    in UTC.
    """
    pub = (
        pl.read_parquet(SOURCE)
        .filter(pl.col("gsp").is_in(["WALP_1", "WALP_B"]))
        .select(time=pl.col("time") + timedelta(minutes=30), gsp="gsp", mw="mw", rank="rank")
        .pivot(on="gsp", index=["time"], values=["mw", "rank"])
        .rename({"mw_WALP_1": "walp_1", "mw_WALP_B": "walp_b", "rank_WALP_1": "rank"})
        .drop("rank_WALP_B")
        .with_columns(
            elexon_sum=pl.col("walp_1") + pl.col("walp_b"),
            run=pl.col("rank").replace_strict(RUN_NAMES, return_dtype=pl.String),
        )
        .drop("rank")
    )
    nged = (
        scan_power()
        .filter(pl.col("time_series_id") == WALPOLE_SERIES_ID)
        .select("time", nged="power")
        .collect()
    )
    return nged.join(pub, on="time", how="full", coalesce=True).sort("time")
