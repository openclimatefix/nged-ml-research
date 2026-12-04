"""Check that the stored demand ensemble summaries equal a rebuild with the pinned `ml_core`.

Primary substation neural net v1 and the BSP and GSP lag networks read the member mean and the
population standard deviation of 7 ENS variables, interpolated member by member to half-hours by
`ml_core.features._nwp._upsample_nwp_to_half_hourly`. The stored tables were built on 2026-10-14 to
2026-11-07 with whichever `ml_core` the workstation held at the time. This script rebuilds a few
runs from the ENS archive with the `ml_core` that `pyproject.toml` pins now, through the same
functions (`e00048_build_frames._half_hourly_rows` and `e00397_prep.summarise`), and prints the
largest absolute difference per column against the stored tables. It fits nothing.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00087-bg2-best-guess-assembled-with-drop-one-ablations:\
ml-experiments/00048-weekly-retraining-confirmation-and-extension-demand-generators:\
ml-experiments/00397-plain-and-attention-mixture-density-network-for-primary-demand:\
ml-experiments/00415-pooled-mixture-density-network-at-bulk-and-grid-supply-points \
    uv run --no-sync python ml-experiments/00745-*/e00745_input_identity.py
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import e00048_build_frames as build  # ty: ignore[unresolved-import]
import e00397_prep as prep  # ty: ignore[unresolved-import]
import e00415_prep as nodes  # ty: ignore[unresolved-import]
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

RUNS: Final[tuple[datetime, ...]] = (
    datetime(2024, 6, 3, tzinfo=UTC),
    datetime(2025, 12, 1, tzinfo=UTC),
    datetime(2026, 8, 3, tzinfo=UTC),
)
"""One run built from the archive in 2026-10, one from a frame stored in 2026-10, one built in
2026-11."""
PRIMARY_DIR: Final[Path] = next(ML_EXPERIMENTS_DATA_DIR.glob("00607-*")) / "work" / "ens_summary"
NODE_DIR: Final[Path] = (
    next(ML_EXPERIMENTS_DATA_DIR.glob("00633-*")) / "inputs" / "ens_summary_nodes"
)
KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]


def archive_partition(*, run: datetime) -> Path:
    """Return a run's folder in the ENS Delta table as the archive names it since 2026-11-18.

    `e00048_build_frames.partition_path` names the folders `init_time=<date>%2000%3A00%3A00.000000`,
    and the table rewritten by the 2020-10-15 back-fill names them
    `init_time=<date>T00%3A00%3A00.000000Z`.
    """
    return build.common.ARCHIVE_DIR / f"init_time={run:%Y-%m-%d}T00%3A00%3A00.000000Z"


build.partition_path = archive_partition


def rebuild(*, run: datetime, targets: pl.DataFrame) -> pl.DataFrame:
    """Return one run's member summaries rebuilt from the ENS archive with the pinned `ml_core`."""
    frame, _ = build._half_hourly_rows(run=run, targets=targets)
    return prep.summarise(frame=frame)


def compare(*, stored: pl.DataFrame, rebuilt: pl.DataFrame, label: str) -> float:
    """Print and return the largest absolute difference over the shared columns and keys."""
    columns = [c for c in stored.columns if c not in KEYS and c in rebuilt.columns]
    joined = stored.join(rebuilt, on=KEYS, how="full", suffix="_new", coalesce=True)
    missing = joined.filter(pl.any_horizontal(pl.col(f"{c}_new").is_null() for c in columns[:1]))
    extra = joined.filter(pl.any_horizontal(pl.col(c).is_null() for c in columns[:1]))
    worst = 0.0
    compared = 0
    for column in columns:
        compared += joined.select(
            (pl.col(column).is_not_null() & pl.col(f"{column}_new").is_not_null()).sum()
        ).item()
        diff = (
            joined.select(
                (pl.col(column).cast(pl.Float64) - pl.col(f"{column}_new").cast(pl.Float64))
                .abs()
                .max()
            ).item()
            or 0.0
        )
        worst = max(worst, float(diff))
    print(
        f"{label}: {stored.height:,} stored rows, {rebuilt.height:,} rebuilt rows, "
        f"{missing.height} stored keys absent from the rebuild, {extra.height} rebuilt keys absent "
        f"from the store, {compared:,} non-null value pairs compared over {len(columns)} columns, "
        f"largest absolute difference {worst:.3g}"
    )
    return worst


def main() -> None:
    """Rebuild each run for the Primaries and the four nodes and compare with the stored tables."""
    primaries = prep.primaries().select("time_series_id", "h3_res_5", "latitude", "longitude")
    node_targets = (
        nodes.series20()
        .filter(pl.col("site").is_in(nodes.NODES))
        .select("time_series_id", "h3_res_5", "latitude", "longitude")
    )
    for run in RUNS:
        name = f"init={run:%Y-%m-%d}.parquet"
        for label, folder, targets in (
            ("Primaries", PRIMARY_DIR, primaries),
            ("BSP and GSP nodes", NODE_DIR, node_targets),
        ):
            stored = pl.read_parquet(folder / name)
            rebuilt = rebuild(run=run, targets=targets).cast(
                {c: pl.Float32 for c in stored.columns if c not in KEYS}
            )
            compare(stored=stored, rebuilt=rebuilt, label=f"{run:%Y-%m-%d} {label}")


if __name__ == "__main__":
    main()
