"""Check that the stored wind inputs equal production's interpolation at the research pin (W0).

The script rebuilds three daily runs' ensemble member rows at the three wind farms with
experiment 666's `build_run`, which calls production's `TabularFeatureEngineer` and therefore
`ml_core.features._nwp._upsample_nwp_to_half_hourly` as pinned in `pyproject.toml`. It summarises
the members with experiment 666's `run_features` and compares the summaries with the stored ones.
Experiment 615's member folder is empty, so the comparison is made on the summaries, not on the
member rows: experiment 659's `wind_features` (built from experiment 259's and 615's member files,
runs to 2026-06-30) and experiment 666's `wind_features` (all runs). One run comes from each era of
member files: experiment 259's hindcast (to 2025-06-16), experiment 615's members (2025-06-17 to
2026-06-15), and experiment 666's rebuilt members (from 2026-06-16). Equality is NaN-aware, and the
script raises unless every stored case has a rebuilt partner, every stored non-null value has a
non-null partner, and every pair is equal.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug> OMP_NUM_THREADS=1 \
        uv run --no-sync python ml-experiments/00745-*/e00745_wind_identity.py
"""

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common  # ty: ignore[unresolved-import]
import e00666_wind_features as features  # ty: ignore[unresolved-import]
import e00666_wind_members as members  # ty: ignore[unresolved-import]
import patito as pt
import polars as pl
from contracts.power_schemas import TimeSeriesMetadata
from contracts.typing_utils import typeddict_to_dict
from studies.pv_dataset import wind_sites

RUNS: Final[dict[str, datetime]] = {
    "experiment 259's hindcast": datetime(2025, 3, 3, tzinfo=UTC),
    "experiment 615's members": datetime(2026, 1, 5, tzinfo=UTC),
    "experiment 666's rebuilt members": datetime(2026, 8, 3, tzinfo=UTC),
}
STORED: Final[dict[str, Path]] = {
    "659": common.E659_FEATURE_DIR,
    "666": common.FEATURE_DIR,
}


def main() -> None:
    """Print the largest difference per run, store, and summary column."""
    config = members.settings()
    sites = wind_sites().select("time_series_id", "site")
    metadata = pt.DataFrame(
        pl.read_parquet(
            config.metadata_path, storage_options=typeddict_to_dict(config.storage_options)
        ).filter(pl.col("time_series_id").is_in(sites["time_series_id"].to_list()))
    ).set_model(TimeSeriesMetadata)
    worst_overall = 0.0
    for era, init in RUNS.items():
        rows = members.build_run(settings=config, metadata=metadata, init=init)
        for row in sites.iter_rows(named=True):
            part = rows.filter(pl.col("time_series_id") == row["time_series_id"])
            mine = features.run_features(rows=part)
            for store, folder in STORED.items():
                old = pl.read_parquet(folder / f"{row['site']}.parquet").join(
                    mine.select("power_fcst_init_time").unique(),
                    on="power_fcst_init_time",
                    how="semi",
                )
                if old.height == 0:
                    print(f"{era} {init:%Y-%m-%d} {row['site']} vs {store}: run not stored")
                    continue
                joined = old.join(mine, on=features.KEYS, how="left", suffix="_new")
                columns = [c for c in old.columns if c not in features.KEYS]
                absent = old.height - old.join(mine, on=features.KEYS, how="semi").height
                worst, unpartnered, unequal = 0.0, 0, 0
                for c in columns:
                    a, b = pl.col(c).cast(pl.Float64), pl.col(f"{c}_new").cast(pl.Float64)
                    same = (a.is_null() & b.is_null()) | (a.is_nan() & b.is_nan()) | (a == b)
                    counts = joined.select(
                        unpartnered=(a.is_not_null() & b.is_null()).sum(),
                        unequal=(~same.fill_null(value=False)).sum(),
                        worst=(a - b).abs().filter((a - b).abs().is_finite()).max(),
                    ).row(0, named=True)
                    unpartnered += counts["unpartnered"]
                    unequal += counts["unequal"]
                    worst = max(worst, float(counts["worst"] or 0.0))
                worst_overall = max(worst_overall, worst)
                print(
                    f"{era} {init:%Y-%m-%d} {row['site']} vs {store}: {old.height - absent:,} of "
                    f"{old.height:,} stored cases matched ({mine.height:,} rebuilt), "
                    f"{(old.height - absent) * len(columns):,} values, {unpartnered} without a "
                    f"partner, {unequal} unequal (NaN-aware), max abs difference {worst:.2e}",
                    flush=True,
                )
                if absent or unpartnered or unequal:
                    msg = f"{era} {row['site']} vs {store}: the rebuild differs"
                    raise AssertionError(msg)
    print(f"largest difference over every run, farm, and store: {worst_overall:.2e}")


if __name__ == "__main__":
    main()
