"""Experiment 786: the day-ahead median of the new bundles against experiment 774's bundle (CPU).

Reads `outputs_contract.parquet` of every fixture origin in three bundles and joins them on the
series, the valid time, and the forecast origin. Prints the mean and the largest absolute difference
of the 50% quantile in points of capacity (percentage points of each Primary's effective capacity),
for all leads and for the day-ahead leads (15 to 38 hours after the 12:00 UTC forecast time).

Usage: python e00786_median_difference.py     (needs DATA_PATH_INTERNAL)
"""

import json
from pathlib import Path
from typing import Final

import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

KEYS: Final = ["time_series_id", "valid_time", "power_fcst_init_time", "origin"]
OWN: Final[Path] = next(ML_EXPERIMENTS_DATA_DIR.glob("00786-*"))
OLD: Final[Path] = (
    next(ML_EXPERIMENTS_DATA_DIR.glob("00741-*")) / "bundles_column_renames" / "drop" / "2026-12"
)
NEW: Final[dict[str, Path]] = {
    "786, holidays 0.107": OWN / "bundle" / "2026-12",
    "786, holidays 0.110 (comparison)": OWN / "h0110" / "bundle" / "2026-12",
}


def median_rows(*, bundle: Path) -> pl.DataFrame:
    """Return the 50% quantile of every fixture row of a bundle, in MW."""
    frames = [
        pl.read_parquet(path)
        .select("time_series_id", "valid_time", "power_fcst_init_time", "q50_mw")
        .with_columns(origin=pl.lit(path.parent.name.removeprefix("origin=")))
        for path in sorted(bundle.glob("fixtures/*/origin=*/outputs_contract.parquet"))
    ]
    return pl.concat(frames)


def main() -> None:
    """Print the differences."""
    primaries = json.loads((NEW["786, holidays 0.107"] / "primaries.json").read_text())["primaries"]
    capacity = pl.DataFrame(
        {
            "time_series_id": [p["time_series_id"] for p in primaries],
            "capacity_mw": [p["effective_capacity_mw"] for p in primaries],
        }
    )
    old = median_rows(bundle=OLD)
    for label, bundle in NEW.items():
        joined = (
            median_rows(bundle=bundle)
            .join(old, on=KEYS, suffix="_774")
            .join(capacity, on="time_series_id")
            .with_columns(
                difference=(pl.col("q50_mw") - pl.col("q50_mw_774")).abs()
                / pl.col("capacity_mw")
                * 100,
                lead_hours=(pl.col("valid_time") - pl.col("power_fcst_init_time")).dt.total_hours(),
            )
        )
        day_ahead = joined.filter(pl.col("lead_hours").is_between(15, 38))
        print(
            f"{label} against 774: {joined.height} rows, mean {joined['difference'].mean():.2e}, "
            f"largest {joined['difference'].max():.2e}; day-ahead {day_ahead.height} rows, mean "
            f"{day_ahead['difference'].mean():.2e} points of capacity"
        )


if __name__ == "__main__":
    main()
