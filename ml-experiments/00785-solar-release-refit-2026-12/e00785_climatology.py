"""Compute each solar farm's climatology table and capacity scale for one refit of experiment 785.

For one refit time, the script reads each farm's cleaned power (`studies.power.scan_power`, MW,
zero readings included) and writes two files beside the refit's fits:

- **`climatology/refit=<date>/<farm>.parquet`**: the 13 delivery quantile levels
  (`contracts.common.DELIVERY_QUANTILES`) of the farm's cleaned power in MW, one row per calendar
  month (1 to 12) and half-hour of the day (0 to 47, where 0 is the period ending at 00:30 UTC),
  from every valid time from experiment 666's first valid time (2024-04-01) up to the cut-off,
  which is one day before the refit, the cut-off of the fits. The month and half-hour come from
  the UTC period-end `time` of `PowerTimeSeries`. A cell holds `n`, the number of readings behind
  it, and each level is Polars' `quantile` with linear interpolation, stored as Float32. The table
  is the fallback that a stale run uses beyond the networks' trained lead of 348 hours.
- **`capacity_scales_refit=<date>.json`**: each farm's per-refit capacity scale `new_mw`, the
  99.9th percentile of cleaned power over the 730 days before the refit, computed by
  experiment 666's `capacity_before`, with the farm's stored effective capacity `old_mw` and
  their ratio.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug> uv run --no-sync python e00785_climatology.py \
        --refit 2026-12-01
"""

import argparse
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import numpy as np
import polars as pl
from contracts.common import DELIVERY_QUANTILES
from studies.power import scan_power
from studies.pv_dataset import pv_sites
from studies.sources import ML_EXPERIMENTS_DATA_DIR

CUTOFF_DAYS: Final[int] = 1
"""The training cut-off is this many days before the refit, as in experiment 745's fit script."""
EXPERIMENT_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00785-solar-release-refit-2026-12"
LEVEL_COLUMNS: Final[tuple[str, ...]] = tuple(f"p{round(q * 100)}" for q in DELIVERY_QUANTILES)


def climatology(*, power: pl.DataFrame) -> pl.DataFrame:
    """Return the quantiles of `power` by month and half-hour of the day.

    Args:
        power: Rows with the UTC period-end `time` and `power` in MW.

    Returns:
        One row per month and half-hour with `n` and the 13 delivery levels in MW.
    """
    keyed = power.with_columns(
        month=pl.col("time").dt.month().cast(pl.Int8),
        half_hour=((pl.col("time").dt.hour() * 2 + pl.col("time").dt.minute() // 30 - 1) % 48).cast(
            pl.Int8
        ),
    )
    return (
        keyed.group_by("month", "half_hour")
        .agg(
            pl.len().alias("n"),
            *[
                pl.col("power").quantile(level, interpolation="linear").alias(name)
                for level, name in zip(DELIVERY_QUANTILES, LEVEL_COLUMNS, strict=True)
            ],
        )
        .sort("month", "half_hour")
    )


def main() -> None:
    """Write the climatology tables and capacity scales of one refit."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--refit", required=True, help="Refit date, for example 2026-12-01.")
    parser.add_argument("--out", type=Path, required=True, help="Folder beside the refit's fits.")
    args = parser.parse_args()
    refit = datetime.fromisoformat(args.refit).replace(tzinfo=UTC)
    cutoff = refit - timedelta(days=CUTOFF_DAYS)
    scales: dict[str, dict[str, float]] = {}
    folder = args.out / "climatology" / f"refit={refit:%Y-%m-%d}"
    if folder.exists():
        msg = f"{folder} exists; a refit's climatology is never overwritten"
        raise FileExistsError(msg)
    folder.mkdir(parents=True)
    for row in pv_sites().iter_rows(named=True):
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
        table = climatology(power=power)
        if table.height != 12 * 48 or not np.isfinite(table.select(LEVEL_COLUMNS).to_numpy()).all():
            msg = f"{row['site']}: {table.height} cells, or a non-finite level"
            raise ValueError(msg)
        path = folder / f"{row['site']}.parquet"
        table.write_parquet(path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)
        scales[row["site"]] = common.capacity_before(
            time_series_id=row["time_series_id"],
            refit=refit,
            old_mw=row["effective_capacity_mw"],
        )
        print(
            f"{row['site']}: {power.height:,} readings to {cutoff:%Y-%m-%d}; smallest cell "
            f"n={table['n'].min()}; scale {scales[row['site']]['new_mw']:.3f} MW",
            flush=True,
        )
    target = args.out / f"capacity_scales_refit={refit:%Y-%m-%d}.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(scales, indent=2))
    tmp.rename(target)


if __name__ == "__main__":
    main()
