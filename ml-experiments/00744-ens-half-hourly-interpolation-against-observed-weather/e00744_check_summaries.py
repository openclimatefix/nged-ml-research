"""Check that the stored Primary, BSP, and GSP ENS summaries match the pinned `ml_core`.

Experiment 744's step 2 compares its recipe with each shipping network's own inputs, so the plan
pins down which `ml_core` built the stored summaries. This script rebuilds 5 runs at 3 series each
with experiment 48's `_half_hourly_rows` (which calls the pinned `_upsample_nwp_to_half_hourly`),
summarises the members as the builders did (mean and population standard deviation, cast to
Float32), and reports the largest absolute difference from the stored files. The runs cover each
build: 2024-06-18 (from the ENS store, written 2026-10-30), 2025-07-01 (a stage 1 pilot frame,
2026-10-14), 2025-07-02 (an experiment 48 frame, 2026-10-16), and 2026-08-18 (written
2026-11-06) of the Primary summaries, and 2026-08-18 of the BSP and GSP summaries (2026-11-07).

The ENS store's run folders were renamed after the builds, so `partition_path` is patched inside
this process to the current names, as experiment 745's `e00745_input_identity.py` does.

    PYTHONPATH=<this folder>:<experiment 48's folder>:<experiment 87's folder> \
        python e00744_check_summaries.py
"""

import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import e00048_build_frames as build  # ty: ignore[unresolved-import]
import e00087_common as series_source  # ty: ignore[unresolved-import]
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

TOLERANCE: Final[float] = 1e-5
CHECKS: Final[tuple[tuple[str, datetime], ...]] = (
    ("00607-*/work/ens_summary", datetime(2024, 6, 18, tzinfo=UTC)),
    ("00607-*/work/ens_summary", datetime(2025, 7, 1, tzinfo=UTC)),
    ("00607-*/work/ens_summary", datetime(2025, 7, 2, tzinfo=UTC)),
    ("00607-*/work/ens_summary", datetime(2026, 8, 18, tzinfo=UTC)),
    ("00633-*/inputs/ens_summary_nodes", datetime(2026, 8, 18, tzinfo=UTC)),
)
KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
SERIES_PER_RUN: Final[int] = 3


def archive_partition(*, run: datetime) -> Path:
    """Return a run's folder under the ENS store's current names."""
    return build.common.ARCHIVE_DIR / f"init_time={run:%Y-%m-%d}T00%3A00%3A00.000000Z"


build.partition_path = archive_partition


def stored_path(*, pattern: str, run: datetime) -> Path:
    """Return a stored summary file."""
    folder = next(ML_EXPERIMENTS_DATA_DIR.glob(pattern.split("/", maxsplit=1)[0])) / "/".join(
        pattern.split("/")[1:]
    )
    return folder / f"init={run:%Y-%m-%d}.parquet"


def main() -> None:
    """Rebuild each run, compare, and exit 1 if any difference exceeds the tolerance."""
    series = series_source.series_table()
    worst_overall = 0.0
    for pattern, run in CHECKS:
        stored = pl.read_parquet(stored_path(pattern=pattern, run=run))
        ids = stored["time_series_id"].unique().sort().to_list()[:SERIES_PER_RUN]
        targets = series.filter(pl.col("time_series_id").is_in(ids)).select(
            "time_series_id", "h3_res_5", "latitude", "longitude"
        )
        rows, _ = build._half_hourly_rows(run=run, targets=targets)
        weather = [c.removeprefix("mean_") for c in stored.columns if c.startswith("mean_")]
        rebuilt = (
            rows.group_by(KEYS)
            .agg(
                *[pl.col(w).mean().alias(f"mean_{w}") for w in weather],
                *[pl.col(w).std(ddof=0).alias(f"std_{w}") for w in weather],
            )
            .cast(dict.fromkeys([f"{k}_{w}" for k in ("mean", "std") for w in weather], pl.Float32))
        )
        mine = stored.filter(pl.col("time_series_id").is_in(ids))
        joined = mine.join(rebuilt, on=KEYS, how="inner", suffix="_rebuilt")
        worst = max(
            joined.select(
                (pl.col(c).cast(pl.Float64) - pl.col(f"{c}_rebuilt").cast(pl.Float64)).abs().max()
            ).item()
            for c in mine.columns
            if c.startswith(("mean_", "std_"))
        )
        worst_overall = max(worst_overall, worst)
        print(
            f"{pattern.split('/')[-1]} {run:%Y-%m-%d}: {len(ids)} series, {joined.height:,} of "
            f"{mine.height:,} stored rows matched, largest absolute difference {worst:.3g}",
            flush=True,
        )
        if joined.height != mine.height:
            worst_overall = float("inf")
    print(
        f"largest difference over all runs: {worst_overall:.3g} (tolerance {TOLERANCE})", flush=True
    )
    sys.exit(0 if worst_overall <= TOLERANCE else 1)


if __name__ == "__main__":
    main()
