"""Check that the stored demand ensemble summaries equal a rebuild with the pinned `ml_core`.

Primary substation neural net v1 and the BSP and GSP lag networks read the member mean and the
population standard deviation of 7 ENS variables, interpolated member by member to half-hours by
`ml_core.features._nwp._upsample_nwp_to_half_hourly`. The stored tables of the three runs checked
were written on 2026-10-30 (Primaries, runs of 2024-06-03 and 2025-12-01), 2026-11-06 (Primaries,
run of 2026-08-03), and 2026-11-07 (nodes, all three runs), with whichever `ml_core` the workstation
held at the time. This script rebuilds a few
runs from the ENS archive with the `ml_core` that `pyproject.toml` pins now, through the same
functions (`e00048_build_frames._half_hourly_rows` and `e00397_prep.summarise`), and prints the
largest absolute difference per column against the stored tables. It reads the ENS archive through
its Delta log, so only the files of the current table version are read. Equality is NaN-aware (two
NaNs or two nulls match), and the script raises unless every stored key and every stored non-null
value has a rebuilt partner and every pair is equal. It fits nothing.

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
"""Three runs whose stored summaries were written on 2026-10-30, 2026-11-06, and 2026-11-07."""
MODEL_ID: Final[str] = "ECMWF_ENS_0_25_degree"
PRIMARY_DIR: Final[Path] = next(ML_EXPERIMENTS_DATA_DIR.glob("00607-*")) / "work" / "ens_summary"
NODE_DIR: Final[Path] = (
    next(ML_EXPERIMENTS_DATA_DIR.glob("00633-*")) / "inputs" / "ens_summary_nodes"
)
KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]


def archive_partition(*, run: datetime) -> Path:
    """Return a marker path naming one run, which `DeltaPolars.scan_parquet` reads through Delta.

    `e00048_build_frames._half_hourly_rows` scans `partition_path(run=run) / "*.parquet"`, which
    reads every file in the run's folder, including files a rewrite of the table has removed from
    the Delta log. This process replaces `partition_path` and the module's `pl` so that the scan
    goes through the Delta log instead; nothing on disk or in any other process changes, and other
    builders that import `partition_path` still name the folders as before the rewrite of
    2026-11-18.
    """
    return build.common.ARCHIVE_DIR / f"run={run:%Y-%m-%dT%H:%M:%S}"


class DeltaPolars:
    """Polars, except that `scan_parquet` of a run marker scans that run through the Delta log."""

    def __getattr__(self, name: str) -> object:
        """Return the Polars attribute of the same name."""
        return getattr(pl, name)

    def scan_parquet(self, source: object, **kwargs: object) -> pl.LazyFrame:
        """Return a Delta scan of one run for a run marker, else Polars' own `scan_parquet`."""
        path = Path(str(source))
        if path.parent.name.startswith("run=") and path.parent.parent == build.common.ARCHIVE_DIR:
            run = datetime.fromisoformat(path.parent.name.removeprefix("run=")).replace(tzinfo=UTC)
            return pl.scan_delta(str(build.common.ARCHIVE_DIR.parent)).filter(
                (pl.col("nwp_model_id") == MODEL_ID) & (pl.col("init_time") == run)
            )
        return pl.scan_parquet(source, **kwargs)  # ty: ignore[invalid-argument-type]


build.partition_path = archive_partition
build.pl = DeltaPolars()


def rebuild(*, run: datetime, targets: pl.DataFrame) -> pl.DataFrame:
    """Return one run's member summaries rebuilt from the ENS archive with the pinned `ml_core`."""
    frame, _ = build._half_hourly_rows(run=run, targets=targets)
    return prep.summarise(frame=frame)


def compare(*, stored: pl.DataFrame, rebuilt: pl.DataFrame, label: str) -> float:
    """Print and return the largest absolute difference; raise on any gap or mismatch."""
    columns = [c for c in stored.columns if c not in KEYS and c in rebuilt.columns]
    joined = stored.join(rebuilt, on=KEYS, how="left", suffix="_new")
    absent_keys = stored.height - stored.join(rebuilt, on=KEYS, how="semi").height
    extra_keys = rebuilt.height - rebuilt.join(stored, on=KEYS, how="semi").height
    worst, compared, unpartnered, unequal = 0.0, 0, 0, 0
    for column in columns:
        old, new = pl.col(column).cast(pl.Float64), pl.col(f"{column}_new").cast(pl.Float64)
        same = (old.is_null() & new.is_null()) | (old.is_nan() & new.is_nan()) | (old == new)
        counts = joined.select(
            compared=(old.is_not_null() & new.is_not_null()).sum(),
            unpartnered=(old.is_not_null() & new.is_null()).sum(),
            unequal=(~same.fill_null(value=False)).sum(),
            worst=(old - new).abs().filter((old - new).abs().is_finite()).max(),
        ).row(0, named=True)
        compared += counts["compared"]
        unpartnered += counts["unpartnered"]
        unequal += counts["unequal"]
        worst = max(worst, float(counts["worst"] or 0.0))
    print(
        f"{label}: {stored.height:,} stored rows, {rebuilt.height:,} rebuilt rows, "
        f"{absent_keys} stored keys absent from the rebuild, {extra_keys} rebuilt keys absent "
        f"from the store, {compared:,} non-null value pairs compared over {len(columns)} columns, "
        f"{unpartnered} stored values without a rebuilt partner, {unequal} unequal pairs "
        f"(NaN-aware), largest absolute difference {worst:.3g}"
    )
    if absent_keys or unpartnered or unequal:
        msg = f"{label}: the rebuild does not reproduce the stored table"
        raise AssertionError(msg)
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
