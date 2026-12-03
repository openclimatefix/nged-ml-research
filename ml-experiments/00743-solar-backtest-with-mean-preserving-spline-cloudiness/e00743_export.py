"""Write arm S's `solar.parquet`, laid out as experiment 666's and processed as experiment 742's.

Experiment 742's `e00742_export.py` (which describes the layout and the night rule in full) with
the arm fixed to S: the seed average, the night mask, the contract grid, the layout, and the
checks are imported from it, and only the reading of the fit files and the daylight flags comes
from experiment 743's data folder. Every quantile is zero on half-hours where the sun is not above
the horizon at the middle of the half-hour. Any older file is deleted before the new one is built.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-*:ml-experiments/00743-* \
        <python> e00743_export.py [--partial]

`--partial` is for a smoke test: it keeps the series and origins that the fit files cover (which
may lie before the backtest year), and skips the checks that need the full year.
"""

import argparse
import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00666_export as old
import e00742_export as e742  # ty: ignore[unresolved-import]
import e00743_common as paths
import polars as pl
from studies.pv_dataset import pv_sites


def solar_frame(*, partial: bool) -> pl.DataFrame:
    """Return arm S's solar file rows, with zeros wherever the sun is not above the horizon."""
    keys = ["time_series_id", "init_time", "time"]
    files = list(paths.FIT_DIR.glob("refit=*_seed=*.parquet"))
    if not files:
        msg = f"arm S has no fit files in {paths.FIT_DIR}"
        raise ValueError(msg)
    seeds = {int(p.stem.split("seed=")[1]) for p in files}
    refits = {p.stem.split("_seed=")[0] for p in files}
    mean = e742.average_seeds(
        files=files,
        keys=keys,
        n_refits=len(refits) if partial else 4,
        n_seeds=len(seeds) if partial else len(common.SEEDS),
    ).rename({"init_time": "nwp_init_time", "time": "valid_time"})
    flags = pl.concat(
        [
            pl.read_parquet(paths.INPUTS_DIR / f"{s}.parquet").select(
                "time_series_id",
                nwp_init_time="init_time",
                valid_time="time",
                daylight="daylight",
            )
            for s in pv_sites()["site"].to_list()
            if (paths.INPUTS_DIR / f"{s}.parquet").exists()
        ]
    )
    if partial:
        full = e742.partial_grid(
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
    night = pl.Series("night", e742.night_mask(frame=joined))
    zeroed = joined.with_columns(
        pl.when(pl.col("daylight") & ~night).then(pl.col(q)).otherwise(0.0).alias(q)
        for q in common.QUANTILES
    ).drop("daylight")
    print(f"{int(night.sum()):,} of {joined.height:,} rows are night", flush=True)
    return old.finish(frame=zeroed)


def main() -> None:
    """Build, check, and write the file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    path = paths.EXPORT_PATH
    path.unlink(missing_ok=True)
    frame = solar_frame(partial=args.partial)
    n_series = frame["time_series_id"].n_unique()
    n_origins = common.N_ORIGINS if not args.partial else frame["nwp_init_time"].n_unique()
    e742.check(frame=frame, n_series=n_series if args.partial else 6, n_origins=n_origins)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.write_parquet(tmp, compression="zstd", row_group_size=e742.ROW_GROUP_SIZE)
    tmp.rename(path)
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
