"""Build experiment 797's input tables: experiment 792's ENS tables with irradiance rescaled by rho.

Each farm's table is experiment 792's table (`e00795_common.ens_input_path`) with three columns
replaced and two added (`rho`, `rho_rows`). For a row of run R and lead-day band d (band 1 is leads
12 to 35.5 hours, band 14 is leads 324 to 347.5 hours):

- **rho(R, d)** is the sum of CAMS half-hour irradiance over the sum of ENS `ghi_mean`, pooled over
  the six farms' half-hours with the sun at least 5 degrees up whose lead-day band is d and whose
  valid time lies from 30 days to 2 days before R. Every ENS run in the window is before R, because
  a valid time at least 2 days before R at a lead of at least 12 hours has a run at least 2.5 days
  before R. rho is clipped to [0.70, 1.30] and set to 1.0 when the window holds under 200 rows.
- **`ghi_mean`** becomes rho times `ghi_mean`.
- **`pl_mean`** becomes `pl_mean` times PL(rho x ghi) / PL(ghi), with PL experiment 666's
  `physics_lite` power on the row's ensemble-mean irradiance, `temp_mean`, and `wind_mean`; rho
  where PL(ghi) is 0.
- **`cell_mean`** becomes `cell_mean` + cell(rho x ghi) - cell(ghi), with cell the Faiman cell
  temperature of the same function. rho = 1 leaves all three columns bit-identical.

The script raises when a row lacks rho or a CAMS value inside a window is null, and writes
`inputs/rho.parquet` (run, band, rho, rows, first and last valid time in the window).

    PYTHONPATH=<folders of experiments 666, 791, 795, and 797> .venv/bin/python e00797_inputs.py
"""

import os
import sys

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_solar_inputs as old
import e00795_common as p795
import e00795_inputs as cams
import e00797_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

REPLACED: tuple[str, ...] = paths.REPLACED_COLUMNS


def apply_rho(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Return `frame` with `ghi_mean`, `pl_mean`, and `cell_mean` rescaled by its `rho` column.

    Args:
        frame: Experiment 792 rows with the columns `ghi_mean`, `temp_mean`, `wind_mean`,
            `pl_mean`, `cell_mean`, and `rho`.

    Returns:
        The same rows with the three columns replaced as the module docstring says.
    """
    ghi = frame["ghi_mean"].to_numpy()
    rho = frame["rho"].to_numpy()
    temp = frame["temp_mean"].to_numpy()
    wind = frame["wind_mean"].to_numpy()
    power_old, cell_old = old.physics_lite(ghi=ghi, temp=temp, wind=wind)
    power_new, cell_new = old.physics_lite(ghi=rho * ghi, temp=temp, wind=wind)
    safe = np.where(power_old > 0.0, power_old, 1.0)
    factor = np.where(power_old > 0.0, power_new / safe, rho)
    return frame.with_columns(
        ghi_mean=pl.Series(rho * ghi),
        pl_mean=pl.Series(frame["pl_mean"].to_numpy() * factor),
        cell_mean=pl.Series(frame["cell_mean"].to_numpy() + (cell_new - cell_old)),
    )


def pooled_pairs(*, sites: list[str]) -> pl.DataFrame:
    """Return, per lead-day band and valid time, the pooled CAMS and ENS irradiance sums.

    Args:
        sites: The farm labels to pool.

    Returns:
        `band`, `time`, `cams`, `ens`, and `n` (the farm half-hours pooled), sorted by band
        and time.

    Raises:
        ValueError: If a half-hour whose valid time can lie in a window lacks a CAMS value.
    """
    pieces = []
    last_window = paths.window_bounds(run=paths.LAST_INIT)[1]
    for site in sites:
        ens = (
            pl.read_parquet(
                p795.ens_input_path(site=site),
                columns=["init_time", "time", "lead_hours", "elevation_deg", "ghi_mean"],
            )
            .filter(
                (pl.col("elevation_deg") >= paths.MIN_ELEVATION_DEG)
                & (pl.col("time") <= last_window)
            )
            .with_columns(paths.band_expr())
        )
        joined = ens.join(cams.cams_half_hourly(site=site), on="time", how="left", validate="m:1")
        missing = joined["ghi_15"].null_count()
        if missing:
            msg = f"farm {site}: {missing} window half-hours lack a CAMS value"
            raise ValueError(msg)
        pieces.append(joined.select("band", "time", cams="ghi_15", ens="ghi_mean", n=pl.lit(1)))
    return (
        pl.concat(pieces)
        .group_by("band", "time")
        .agg(pl.col("cams").sum(), pl.col("ens").sum(), pl.col("n").sum())
        .sort("band", "time")
    )


def build_rho(*, sites: list[str], runs: list) -> pl.DataFrame:
    """Return rho for every run and band: `init_time`, `band`, `rho`, `rows`, window ends.

    Args:
        sites: The farm labels to pool.
        runs: The 00 UTC runs (datetimes) to compute rho for.

    Returns:
        One row per run and band, with the clipped `rho`, the pooled `rows` count, and the first
        and last valid time in the window (null for an empty window).
    """
    pairs = pooled_pairs(sites=sites)
    run_us = np.array([int(r.timestamp() * 1_000_000) for r in runs], dtype=np.int64)
    out = []
    day_us = 86_400 * 1_000_000
    for band in range(1, paths.N_BANDS + 1):
        sub = pairs.filter(pl.col("band") == band)
        times = sub["time"].dt.epoch("us").to_numpy()
        cum_c = np.concatenate([[0.0], np.cumsum(sub["cams"].to_numpy())])
        cum_e = np.concatenate([[0.0], np.cumsum(sub["ens"].to_numpy())])
        cum_n = np.concatenate([[0], np.cumsum(sub["n"].to_numpy())])
        lo = np.searchsorted(times, run_us - paths.RHO_WINDOW_DAYS * day_us, side="left")
        hi = np.searchsorted(times, run_us - paths.RHO_LAG_DAYS * day_us, side="right")
        rows = cum_n[hi] - cum_n[lo]
        sum_c, sum_e = cum_c[hi] - cum_c[lo], cum_e[hi] - cum_e[lo]
        ok = (rows >= paths.RHO_MIN_ROWS) & (sum_e > 0)
        rho = np.where(ok, np.clip(sum_c / np.where(sum_e > 0, sum_e, 1.0), *paths.RHO_CLIP), 1.0)
        first = np.where(hi > lo, times[np.minimum(lo, len(times) - 1)], 0)
        last = np.where(hi > lo, times[np.maximum(hi - 1, 0)], 0)
        out.append(
            pl.DataFrame(
                {
                    "init_time": pl.Series(runs).dt.cast_time_unit("us"),
                    "band": pl.Series([band] * len(runs), dtype=pl.Int64),
                    "rho": rho,
                    "rows": rows.astype(np.int64),
                    "first_valid": pl.Series(first).cast(pl.Datetime("us", "UTC")),
                    "last_valid": pl.Series(last).cast(pl.Datetime("us", "UTC")),
                }
            ).with_columns(
                first_valid=pl.when(pl.col("rows") > 0).then(pl.col("first_valid")),
                last_valid=pl.when(pl.col("rows") > 0).then(pl.col("last_valid")),
            )
        )
    return pl.concat(out).sort("init_time", "band")


def rebuild(*, site: str, rho: pl.DataFrame) -> pl.DataFrame:
    """Return one farm's table with rho joined on (run, band) and the three columns rescaled."""
    table = pl.read_parquet(p795.ens_input_path(site=site)).with_columns(paths.band_expr())
    merged = table.join(
        rho.select("init_time", "band", "rho", rho_rows="rows"),
        on=["init_time", "band"],
        how="left",
        validate="m:1",
    )
    if merged["rho"].null_count():
        msg = f"farm {site}: {merged['rho'].null_count()} rows lack rho"
        raise ValueError(msg)
    return apply_rho(frame=merged).drop("band")


def main() -> None:
    """Write `inputs/rho.parquet` and one table per farm to `INPUT_DIR`."""
    paths.INPUT_DIR.mkdir(parents=True, exist_ok=True)
    sites = pv_sites()["site"].to_list()
    runs = (
        pl.read_parquet(p795.ens_input_path(site=sites[0]), columns=["init_time"])["init_time"]
        .unique()
        .sort()
        .to_list()
    )
    rho = build_rho(sites=sites, runs=runs)
    tmp = paths.RHO_PATH.with_suffix(".tmp")
    rho.write_parquet(tmp)
    tmp.rename(paths.RHO_PATH)
    full = rho.filter(pl.col("rows") >= paths.RHO_MIN_ROWS)
    print(
        f"rho: {rho.height:,} run-bands; {full.height:,} with a full window; "
        f"range {full['rho'].min():.3f} to {full['rho'].max():.3f}",
        flush=True,
    )
    for site in sites:
        out = paths.input_path(site=site)
        table = rebuild(site=site, rho=rho)
        tmp = out.with_suffix(".tmp")
        table.write_parquet(tmp)
        tmp.rename(out)
        print(f"farm {site}: {table.height:,} rows written", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
    sys.exit(0)
