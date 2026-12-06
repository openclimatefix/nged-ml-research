"""Experiment 769: join NGED's series 27 (Walpole) and 28 (Bicker Fen) to Elexon's GSP flows.

Reads experiment 768's `gsp_power.parquet` (Elexon flow CDCA-I030, MW, import positive, latest
settlement run per half-hour, stamped at the period start) and NGED's series 27 and 28 (stamped at
the period end). Both are put on the period-end stamp. Series 27 is compared with the sum of
`WALP_1` and `WALP_B`, and series 28 with `BICF_1`. Run with `DATA_PATH_INTERNAL` set.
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


def half_hourly() -> pl.DataFrame:
    """Return one row per half-hour with `nged`, `walp_1`, `walp_b`, `elexon_sum`, and `run`.

    The Elexon columns are null unless both ids have a reading. The `time` column is the period end
    in UTC. `run` is the earlier (less settled) run type of the two ids.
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
    return nged.join(pub, on="time", how="full", coalesce=True).sort("time")


def paired(*, series_id: int) -> pl.DataFrame:
    """Return the half-hours where NGED's series and its Elexon flow both have a reading.

    Columns: `time` (period end, UTC), `nged`, `elexon` (sum of the ids in `ELEXON_IDS`, MW,
    import positive), and `diff` (`nged` minus `elexon`).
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
    return (
        nged.join(pub, on="time", how="inner")
        .drop_nulls()
        .with_columns(diff=pl.col("nged") - pl.col("elexon"))
        .sort("time")
    )
