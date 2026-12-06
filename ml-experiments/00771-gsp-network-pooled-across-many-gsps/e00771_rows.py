"""Experiment 771: the training matrices of the two NGED GSPs and the admitted public GSPs (CPU).

`build_site` is experiment 633's `build_site` (a copy of experiment 620's) without its final step,
which appends the new rows to experiment 564's stored matrix; every row is rebuilt here from the
ensemble summaries, the solar angles, the calendar, and the lags of the extended power grid, so the
same code builds every site. For series 27 and 28 the summaries are the per-run files of experiment
760 (read only); for a public GSP they are `inputs/ens_summary_gsps`.

Usage: python e00771_rows.py [--subset all] [--sites G01 G02 ...]
"""

import argparse
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import e00087_common as common  # ty: ignore[unresolved-import]
import e00087_fit_demand as fd  # ty: ignore[unresolved-import]
import e00397_prep as prep  # ty: ignore[unresolved-import]
import e00633_common as k633  # ty: ignore[unresolved-import]
import e00771_common as k
import e00771_sites as sites
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

GRID_END: Final[datetime] = datetime(2026, 12, 19, 23, 30, tzinfo=UTC)
"""The grid of experiment 760, which covers the valid times of origins to 2026-12-04."""
NGED_SUMMARIES: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR
    / "00760-gsp-extended-folds-arm-r-family"
    / "inputs"
    / "ens_summary_nodes"
)
RAW_DIR: Final[Path] = k.INPUTS / "raw" / "summary"


def build_site(*, site: str) -> dict[str, np.ndarray]:
    """Return a site's raw matrix: features, target share of capacity, valid time, origin, lead."""
    series, arrays = fd._series_and_arrays()
    row = next(r for r in series.iter_rows(named=True) if r["site"] == site)
    prep.SUMMARY_DIR = NGED_SUMMARIES if site in sites.NGED_SITES else k.SUMMARIES
    summary = (
        pl.scan_parquet(prep.SUMMARY_DIR / "init=*.parquet")
        .filter(pl.col("time_series_id") == row["time_series_id"])
        .collect()
    )
    idx = np.asarray(common.grid_index(times=summary["valid_time"]))
    power = common.take(values=arrays[site].power, index=idx) * row["effective_capacity_mw"]
    rows = summary.with_columns(power=pl.Series(power).cast(pl.Float32))
    rows = rows.filter(
        pl.col("power").is_finite() & (pl.col("valid_time") > pl.col("power_fcst_init_time"))
    )
    rows = common.with_derived(frame=rows, latitude=row["latitude"], longitude=row["longitude"])
    rows = rows.with_columns(
        lead_hours=(pl.col("valid_time") - pl.col("power_fcst_init_time")).dt.total_minutes() / 60.0
    )
    rows = fd.add_lags(frame=rows, power=arrays[site].power, a7=False)
    rows = rows.with_columns(capacity=pl.lit(float(row["effective_capacity_mw"])))
    return {
        "x": prep.feature_matrix(frame=rows, scheme="summary"),
        "y": (rows["power"] / rows["capacity"]).to_numpy().astype(np.float32),
        "valid": rows["valid_time"].dt.epoch("us").to_numpy(),
        "origin": rows["power_fcst_init_time"].dt.epoch("us").to_numpy(),
        "lead": rows["lead_hours"].to_numpy().astype(np.float32),
    }


def main() -> None:
    """Write each requested site's matrix atomically, skipping those that exist."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="all")
    parser.add_argument("--sites", nargs="*", default=None)
    args = parser.parse_args()
    k633.GRID_END = GRID_END  # ty: ignore[invalid-assignment]
    k633.redirect()
    table = sites.install(subset=args.subset)
    wanted = args.sites or table["site"].to_list()
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for site in wanted:
        target = RAW_DIR / f"{site}.npz"
        if k.stamp_matches(path=target, group="inputs"):
            print(f"{site}: exists", flush=True)
            continue
        data = build_site(site=site)
        partial = target.with_name(target.name + ".partial")
        with partial.open("wb") as handle:
            np.savez(handle, **data)  # ty: ignore[invalid-argument-type]
        partial.replace(target)
        k.write_stamp(path=target, group="inputs")
        print(
            f"{site}: {len(data['y']):,} rows, finite x {np.isfinite(data['x']).mean():.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
