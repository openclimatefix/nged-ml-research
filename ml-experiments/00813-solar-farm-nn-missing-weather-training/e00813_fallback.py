r"""Write today's fallback F: each farm's power climatology by month and half-hour, per refit.

For each refit, the table is experiment 785's `climatology()` of the farm's cleaned power from
2024-04-01 up to the refit's cut-off (the refit minus one day), at the 13 delivery levels in MW.

    PYTHONPATH=<folders of experiments 666 and 785, and this one> OMP_NUM_THREADS=1 \
        .venv/bin/python ml-experiments/00813-*/e00813_fallback.py [--refits 2025-09-01]
"""

import argparse
import os
from datetime import UTC, datetime, timedelta

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00785_climatology as clim785
import e00795_common as p795
import e00813_common as paths
import polars as pl
from studies.power import scan_power
from studies.pv_dataset import pv_sites


def main() -> None:
    """Write the fallback table of every refit and farm that does not exist yet."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--refits", nargs="+", default=None)
    parser.add_argument("--sites", nargs="+", default=None)
    args = parser.parse_args()
    refits = (
        [datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits]
        if args.refits
        else [datetime(d.year, d.month, 1, tzinfo=UTC) for d in p795.ORIGIN_MONTHS]
    )
    sites = pv_sites()
    if args.sites:
        sites = sites.filter(pl.col("site").is_in(args.sites))
    for refit in refits:
        cutoff = refit - timedelta(days=p795.REFIT_GAP_DAYS)
        for row in sites.iter_rows(named=True):
            path = paths.FALLBACK_DIR / f"refit={refit:%Y-%m-%d}" / f"{row['site']}.parquet"
            if path.exists():
                continue
            power = (
                scan_power()
                .filter(
                    (pl.col("time_series_id") == row["time_series_id"])
                    & (pl.col("time") >= common.ENS_START)
                    & (pl.col("time") < cutoff)
                    & pl.col("power").is_not_null()
                )
                .select("time", "power")
                .collect()
            )
            table = clim785.climatology(power=power).with_columns(series=pl.lit(row["site"]))
            if table.height != 12 * 48:
                msg = f"{row['site']}: {table.height} cells, expected 576"
                raise ValueError(msg)
            path.parent.mkdir(parents=True, exist_ok=True)
            table.write_parquet(path.with_suffix(".tmp"))
            path.with_suffix(".tmp").rename(path)
            print(f"{refit:%Y-%m-%d} {row['site']}: {table.height} cells", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
