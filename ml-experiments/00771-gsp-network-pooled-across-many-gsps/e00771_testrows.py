"""Experiment 771: the test matrices of every site (CPU).

Writes `inputs/raw_test/summary/{site}.npz`: every half-hour of the daily 09:00 UTC origins
2024-11-01 to 2026-11-30 (760 origins), built as experiment 760's `build_test_site` builds them (a
copy of experiment 669's), with the target NaN where no reading exists. For series 27 and 28
(sites D6 and D1) the rows are gated against experiment 760's own `raw_test` file: the keys and
every column must be equal.

Usage: python e00771_testrows.py [--sites G01 ...] [--subset all]
"""

import argparse
from datetime import UTC, datetime
from typing import Final

import e00087_common as common  # ty: ignore[unresolved-import]
import e00087_fit_demand as fd  # ty: ignore[unresolved-import]
import e00397_prep as prep  # ty: ignore[unresolved-import]
import e00633_common as k633  # ty: ignore[unresolved-import]
import e00771_common as k
import e00771_rows as rows
import e00771_sites as sites
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

FIRST_ORIGIN_DAY: Final[datetime] = datetime(2024, 11, 1, tzinfo=UTC)
LAST_ORIGIN_DAY: Final[datetime] = datetime(2026, 11, 30, tzinfo=UTC)
N_ORIGINS: Final[int] = (LAST_ORIGIN_DAY - FIRST_ORIGIN_DAY).days + 1
OUT: Final = k.INPUTS / "raw_test" / "summary"
E760_TEST: Final = (
    ML_EXPERIMENTS_DATA_DIR
    / "00760-gsp-extended-folds-arm-r-family"
    / "inputs"
    / "raw_test"
    / "summary"
)


def build_test_site(*, site: str) -> dict[str, np.ndarray]:
    """Return a site's test matrix: every half-hour of the origins 2024-11-01 to 2026-11-30."""
    series, arrays = fd._series_and_arrays()
    row = next(r for r in series.iter_rows(named=True) if r["site"] == site)
    folder = rows.NGED_SUMMARIES if site in sites.NGED_SITES else k.SUMMARIES
    summary = (
        pl.scan_parquet(folder / "init=*.parquet")
        .filter(pl.col("time_series_id") == row["time_series_id"])
        .filter(
            (pl.col("power_fcst_init_time") >= FIRST_ORIGIN_DAY.replace(hour=9))
            & (pl.col("power_fcst_init_time") <= LAST_ORIGIN_DAY.replace(hour=9))
        )
        .collect()
    )
    got = summary["power_fcst_init_time"].n_unique()
    if got != N_ORIGINS:
        msg = f"{site}: {got} origins, expected {N_ORIGINS}"
        raise ValueError(msg)
    idx = np.asarray(common.grid_index(times=summary["valid_time"]))
    power = common.take(values=arrays[site].power, index=idx) * row["effective_capacity_mw"]
    frame = summary.with_columns(power=pl.Series(power).cast(pl.Float32))
    frame = frame.filter(pl.col("valid_time") > pl.col("power_fcst_init_time"))
    frame = common.with_derived(frame=frame, latitude=row["latitude"], longitude=row["longitude"])
    frame = frame.with_columns(
        lead_hours=(pl.col("valid_time") - pl.col("power_fcst_init_time")).dt.total_minutes() / 60.0
    )
    frame = fd.add_lags(frame=frame, power=arrays[site].power, a7=False)
    frame = frame.with_columns(capacity=pl.lit(float(row["effective_capacity_mw"])))
    return {
        "x": prep.feature_matrix(frame=frame, scheme="summary"),
        "y": (frame["power"] / frame["capacity"]).to_numpy().astype(np.float32),
        "valid": frame["valid_time"].dt.epoch("us").to_numpy(),
        "origin": frame["power_fcst_init_time"].dt.epoch("us").to_numpy(),
        "lead": frame["lead_hours"].to_numpy().astype(np.float32),
    }


def gate_against_760(*, site: str, built: dict[str, np.ndarray]) -> dict[str, int | bool]:
    """Compare an NGED site's rows with experiment 760's `raw_test` rows, key by key."""
    with np.load(E760_TEST / f"{site}.npz") as handle:
        stored = {key: handle[key] for key in ("x", "y", "valid", "origin", "lead")}
    a, b = (
        np.lexsort((built["valid"], built["origin"])),
        np.lexsort((stored["valid"], stored["origin"])),
    )
    keys_equal = (
        len(a) == len(b)
        and np.array_equal(built["origin"][a], stored["origin"][b])
        and np.array_equal(built["valid"][a], stored["valid"][b])
    )
    if not keys_equal:
        msg = f"{site}: test-row keys differ from experiment 760's"
        raise ValueError(msg)
    x_equal = np.array_equal(built["x"][a], stored["x"][b], equal_nan=True)
    y_close = bool(np.allclose(built["y"][a], stored["y"][b], atol=1e-6, equal_nan=True))
    if not (x_equal and y_close):
        msg = f"{site}: test rows differ from experiment 760's: x {x_equal}, y {y_close}"
        raise ValueError(msg)
    return {"rows": len(a), "keys_equal": True, "x_equal": True, "y_close": True}


def main() -> None:
    """Write each requested site's test matrix atomically."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="all")
    parser.add_argument("--sites", nargs="*", default=None)
    args = parser.parse_args()
    k633.GRID_END = rows.GRID_END  # ty: ignore[invalid-assignment]
    k633.redirect()
    table = sites.install(subset=args.subset)
    OUT.mkdir(parents=True, exist_ok=True)
    for site in args.sites or table["site"].to_list():
        target = OUT / f"{site}.npz"
        if k.stamp_matches(path=target, group="inputs"):
            print(f"{site}: exists", flush=True)
            continue
        built = build_test_site(site=site)
        if site in sites.NGED_SITES:
            print(
                site,
                "gate against experiment 760:",
                gate_against_760(site=site, built=built),
                flush=True,
            )
        partial = target.with_name(target.name + ".partial.npz")
        np.savez(partial, **built)  # ty: ignore[invalid-argument-type]
        partial.replace(target)
        k.write_stamp(path=target, group="inputs")
        print(f"{site}: {len(built['y']):,} rows", flush=True)


if __name__ == "__main__":
    main()
