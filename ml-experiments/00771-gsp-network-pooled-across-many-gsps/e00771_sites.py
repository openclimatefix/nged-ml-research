"""Experiment 771: extend the legacy 20-series tables with the admitted public GSPs (CPU).

Experiment 87's `series_table()` and experiment 87's `_series_and_arrays()` hold 20 NGED series and
their arrays, and experiment 633's `build_site` and the later stages read them. `install()` makes
both return the two NGED GSPs (series 27 and 28, sites D6 and D1) plus one row per admitted public
GSP, with a site label `G01`, `G02`, ... that is the GSP's `summary_rank` (a gap marks a GSP that
the polygon rule excluded), so `build_site(site="G01")` builds that GSP's rows from its summaries
and its settled power. Elexon labels a settlement period by its start and the grid labels each
half-hour by its end, so the power moves on by 30 minutes.

A public GSP's power on the dense grid is its Elexon settled power (MW) divided by its scoring
capacity, so the target is a share of capacity like the NGED series. Its half-hours with no
reading stay NaN. Its ERA5 stage-1 features are NaN: stage 1 is not run for arms O2, PN, and PA.
"""

from pathlib import Path
from typing import Any, Final

import e00771_common as k
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

SITE_FORMAT: Final[str] = "G{rank:02d}"
NGED_SITES: Final[tuple[str, ...]] = ("D1", "D6")
"""Site labels of series 28 (Bicker Fen) and series 27 (Walpole)."""
E760_OBSERVED: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR
    / "00760-gsp-extended-folds-arm-r-family"
    / "inputs"
    / "observed.parquet"
)
"""Experiment 760's power grid of the NGED series: series 28 with its corrected sign, to 2026-12."""


def gsp_rows() -> pl.DataFrame:
    """Return the admitted GSPs in the series-table layout of experiment 87."""
    admitted = (
        pl.read_parquet(k.ADMISSION_TABLE)
        .filter(pl.col("admitted"))
        .sort("summary_rank")
        .with_columns(rank=pl.col("summary_rank"))
    )
    return admitted.select(
        time_series_id=(pl.col("rank") + k.GSP_ID_BASE).cast(pl.Int32),
        site=pl.col("rank").map_elements(
            lambda r: SITE_FORMAT.format(rank=r), return_dtype=pl.String
        ),
        gsp=pl.col("gsp"),
        group=pl.lit("GSP"),
        substation_type=pl.lit("GSP"),
        units=pl.lit("MW"),
        latitude=pl.col("lat"),
        longitude=pl.col("lon"),
        h3_res_5=pl.col("h3_res_5"),
        effective_capacity_mw=pl.col("scoring_capacity_mw"),
    )


def extended_series_table(*, original: pl.DataFrame, subset: str = "all") -> pl.DataFrame:
    """Return the two NGED GSP rows plus the public GSPs' rows (`subset`: all, near, or none)."""
    nged = original.filter(pl.col("site").is_in(list(NGED_SITES)))
    gsps = gsp_rows()
    if subset == "near":
        near = set(
            pl.read_parquet(k.ADMISSION_TABLE)
            .filter(pl.col("near_nged") & pl.col("admitted"))["gsp"]
            .to_list()
        )
        gsps = gsps.filter(pl.col("gsp").is_in(sorted(near)))
    elif subset == "none":
        gsps = gsps.head(0)
    columns = [c for c in nged.columns if c in gsps.columns]
    return pl.concat(
        [nged.select(columns), gsps.select(columns)], how="vertical_relaxed"
    ).with_columns(pl.col("time_series_id").cast(pl.Int32))


def gsp_power_on_grid(*, gsp: str, capacity_mw: float, common: Any) -> np.ndarray:
    """Return a GSP's settled power over capacity on experiment 87's dense half-hourly grid."""
    power = pl.read_parquet(k.GSP_POWER, columns=["gsp", "time", "mw"]).filter(pl.col("gsp") == gsp)
    # Elexon's `time` is the start of the settlement period, but experiment 87's grid labels each
    # half-hour by its end (as NGED's telemetry does), so the label moves on by 30 minutes.
    index = np.asarray(
        common.grid_index(times=power.select(pl.col("time") + pl.duration(minutes=30))["time"])
    )
    values = np.full(len(common.grid_times()), np.nan, dtype=np.float32)
    keep = (index >= 0) & (index < len(values))
    values[index[keep]] = (power["mw"].to_numpy()[keep] / capacity_mw).astype(np.float32)
    return values


def install(*, subset: str = "all") -> pl.DataFrame:
    """Patch experiment 87's series table and array cache; return the extended series table."""
    import e00087_common as common  # ty: ignore[unresolved-import]
    import e00087_fit_demand as fd  # ty: ignore[unresolved-import]

    common.OBSERVED_PATH = E760_OBSERVED
    original = common.series_table()
    table = extended_series_table(original=original, subset=subset)
    arrays = common.load_series_arrays(series=original.filter(pl.col("site").is_in(NGED_SITES)))
    template = arrays[NGED_SITES[0]]
    for row in gsp_rows().iter_rows(named=True):
        if row["site"] not in table["site"].to_list():
            continue
        power = gsp_power_on_grid(
            gsp=row["gsp"], capacity_mw=row["effective_capacity_mw"], common=common
        )
        features = np.full_like(template.features, np.nan)
        arrays[row["site"]] = common.SeriesArrays(
            features=features, power=power, valid_time=template.valid_time
        )
    common.series_table = lambda: table
    fd._CACHE.clear()
    fd._CACHE.update({"series": table, "arrays": arrays, "rows": {}, "anomaly": {}})
    return table
