"""Write one arm's `solar.parquet`, laid out as experiment 666's and post-processed alike.

The layout is that of `e00666_export.py` (which describes it in full): per series, daily origins
from 2025-11-01 to 2026-10-31 (365) and 672 half-hours from 12:00 UTC on the origin day, with
`time_series_id` (Int8, the original id), `valid_time`, `nwp_init_time`, `power_fcst_init_time`,
and the 11 quantiles as Float32 MW, averaged over the 3 seeds quantile by quantile and sorted
within the row. The file is sorted by `time_series_id`, `power_fcst_init_time`, `valid_time`,
written with ZSTD in row groups of 91,980 rows (16 groups), as the stored file is.

Post-processing, as the backtest folder's README documents for `solar.parquet`: every quantile is
zero on half-hours where the sun is not above the horizon at the middle of the half-hour (the
apparent zenith at `valid_time` minus 15 minutes is 90 degrees or more), a rule copied from
`e00668_clamp_fixes.py`. Half-hours without daylight in experiment 666's sense carry no forecast
and are zero too; they all fall under the same rule. The file goes to this experiment's
`export/<arm>/` folder, never to the shared backtest folder, and any older file there is deleted
before the new one is built.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-* <python> e00742_export.py --arm I \
        [--partial]

`--partial` is for a smoke test: it keeps the series and origins that the fit files cover (which
may lie before the backtest year), and skips the checks that need the full year.
"""

import argparse
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00666_export as old
import e00742_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites
from studies.solar import zenith

ROW_GROUP_SIZE: Final[int] = 91_980


def average_seeds(
    *, files: list[Path], keys: list[str], n_refits: int, n_seeds: int
) -> pl.DataFrame:
    """Return the seed-averaged, row-sorted quantiles (MW) of the fit files."""
    frame = pl.concat([pl.read_parquet(p) for p in sorted(files)])
    seeds = frame.group_by("refit").agg(n=pl.col("seed").n_unique())
    if frame["refit"].n_unique() != n_refits or (seeds["n"] != n_seeds).any():
        msg = "a refit lacks a seed or a refit is missing"
        raise ValueError(msg)
    mean = frame.group_by(keys).agg(
        pl.col(common.QUANTILES).mean(), seeds=pl.len(), refits=pl.col("refit").n_unique()
    )
    if (mean["seeds"] != n_seeds).any() or (mean["refits"] != 1).any():
        msg = f"a case is not predicted by exactly {n_seeds} seeds of one refit"
        raise ValueError(msg)
    values = np.sort(mean.select(common.QUANTILES).to_numpy(), axis=1)
    return mean.select(keys).with_columns(
        **{q: pl.Series(values[:, i]) for i, q in enumerate(common.QUANTILES)}
    )


def night_mask(*, frame: pl.DataFrame) -> np.ndarray:
    """Return True on rows where the sun is not above the horizon at the middle of the half-hour."""
    night = np.zeros(frame.height, dtype=bool)
    ids = frame["time_series_id"].to_numpy()
    for rec in pv_sites().iter_rows(named=True):
        selected = np.flatnonzero(ids == rec["time_series_id"])
        if len(selected) == 0:
            continue
        middle = frame["valid_time"].gather(selected.tolist()).dt.offset_by("-15m")
        angle = zenith(stamps=middle, latitude=rec["latitude"], longitude=rec["longitude"])
        night[selected] = ~(np.asarray(angle) < 90.0)
    return night


def partial_grid(*, ids: list[int], runs: list[datetime]) -> pl.DataFrame:
    """Return the contract's keys for the given series and 00 UTC runs (a smoke test's grid)."""
    offsets = pl.Series(
        [
            timedelta(hours=common.RUN_TO_ORIGIN_HOURS, minutes=30 * k)
            for k in range(common.HORIZON_HALF_HOURS)
        ]
    )
    return (
        pl.DataFrame({"time_series_id": pl.Series(ids, dtype=pl.Int32)})
        .join(
            pl.DataFrame({"nwp_init_time": pl.Series(runs, dtype=pl.Datetime("us", "UTC"))}),
            how="cross",
        )
        .join(pl.DataFrame({"offset": offsets}), how="cross")
        .with_columns(valid_time=pl.col("nwp_init_time") + pl.col("offset"))
        .drop("offset")
    )


def solar_frame(*, arm: paths.ArmType, partial: bool) -> pl.DataFrame:
    """Return the solar file's rows, with zeros wherever the sun is not above the horizon."""
    keys = ["time_series_id", "init_time", "time"]
    files = list(paths.fit_dir(arm=arm).glob("refit=*_seed=*.parquet"))
    if not files:
        msg = f"arm {arm} has no fit files in {paths.fit_dir(arm=arm)}"
        raise ValueError(msg)
    seeds = {int(p.stem.split("seed=")[1]) for p in files}
    refits = {p.stem.split("_seed=")[0] for p in files}
    mean = average_seeds(
        files=files,
        keys=keys,
        n_refits=len(refits) if partial else 4,
        n_seeds=len(seeds) if partial else len(common.SEEDS),
    ).rename({"init_time": "nwp_init_time", "time": "valid_time"})
    folder = paths.inputs_dir(arm=arm)
    flags = pl.concat(
        [
            pl.read_parquet(folder / f"{s}.parquet").select(
                "time_series_id",
                nwp_init_time="init_time",
                valid_time="time",
                daylight="daylight",
            )
            for s in pv_sites()["site"].to_list()
            if (folder / f"{s}.parquet").exists()
        ]
    )
    if partial:
        full = partial_grid(
            ids=mean["time_series_id"].unique().sort().to_list(),
            runs=mean["nwp_init_time"].unique().sort().to_list(),
        )
    else:
        full = old.grid(ids=pv_sites()["time_series_id"].to_list())
    joined = full.join(
        flags, on=["time_series_id", "nwp_init_time", "valid_time"], how="left"
    ).join(mean, on=["time_series_id", "nwp_init_time", "valid_time"], how="left")
    if joined["daylight"].null_count():
        msg = "a half-hour of the contract has no row in the solar inputs"
        raise ValueError(msg)
    lost = joined.filter(pl.col("daylight") & pl.col("q50").is_null()).height
    if lost:
        msg = f"{lost} daylight half-hours have no forecast"
        raise ValueError(msg)
    night = pl.Series("night", night_mask(frame=joined))
    zeroed = joined.with_columns(
        pl.when(pl.col("daylight") & ~night).then(pl.col(q)).otherwise(0.0).alias(q)
        for q in common.QUANTILES
    ).drop("daylight")
    changed = int((night & joined["daylight"] & (joined["q50"].fill_null(0.0) != 0.0)).sum())
    print(
        f"{int(night.sum()):,} of {joined.height:,} rows are night; "
        f"{changed:,} daylight rows had a nonzero q50 that the night rule zeroed",
        flush=True,
    )
    return old.finish(frame=zeroed)


def check(*, frame: pl.DataFrame, n_series: int, n_origins: int) -> None:
    """Assert the layout of experiment 666's file and print what was checked."""
    quantiles = frame.select(list(common.QUANTILES)).to_numpy()
    assert frame.columns == [*old.KEY_COLUMNS, *common.QUANTILES], "columns or their order"
    assert frame.schema["time_series_id"] == pl.Int8, "time_series_id is not Int8"
    assert all(frame.schema[q] == pl.Float32 for q in common.QUANTILES), "a quantile is not Float32"
    origins = frame.group_by("time_series_id").agg(n=pl.col("nwp_init_time").n_unique())
    assert (origins["n"] == n_origins).all(), f"a series lacks exactly {n_origins} origins"
    expected = n_series * n_origins * common.HORIZON_HALF_HOURS
    assert frame.height == expected, f"{frame.height} rows, expected {expected}"
    assert frame.select(old.KEY_COLUMNS).n_unique() == frame.height, "duplicate keys"
    assert np.isfinite(quantiles).all(), "a null or non-finite quantile"
    assert (np.diff(quantiles, axis=1) >= 0).all(), "quantiles cross"
    assert (quantiles >= 0).all(), "a negative quantile"
    for column in ("valid_time", "nwp_init_time", "power_fcst_init_time"):
        assert frame.schema[column] == pl.Datetime("us", "UTC"), f"{column} is not UTC"
    assert (frame["nwp_init_time"].dt.hour() == 0).all(), "a run not at 00 UTC"
    assert (frame["power_fcst_init_time"] - frame["nwp_init_time"] == timedelta(hours=12)).all(), (
        "an origin not 12 h after its run"
    )
    sorted_ok = frame.equals(
        frame.sort("time_series_id", "power_fcst_init_time", "valid_time", maintain_order=True)
    )
    assert sorted_ok, "not sorted by series, origin, valid time"
    print(
        f"solar: {frame.height:,} rows = {n_series} series x {n_origins} origins x "
        f"{common.HORIZON_HALF_HOURS}; no duplicate keys, nulls, crossings, or negatives; UTC",
        flush=True,
    )


def main() -> None:
    """Build, check, and write the file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=paths.ARMS, required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    path = paths.export_path(arm=args.arm)
    path.unlink(missing_ok=True)
    frame = solar_frame(arm=args.arm, partial=args.partial)
    n_series = frame["time_series_id"].n_unique()
    n_origins = common.N_ORIGINS if not args.partial else frame["nwp_init_time"].n_unique()
    check(frame=frame, n_series=n_series if args.partial else 6, n_origins=n_origins)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.write_parquet(tmp, compression="zstd", row_group_size=ROW_GROUP_SIZE)
    tmp.rename(path)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
