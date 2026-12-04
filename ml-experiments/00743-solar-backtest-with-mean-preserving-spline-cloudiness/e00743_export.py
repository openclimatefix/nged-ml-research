"""Write the ten-seed `solar.parquet` of arm S and of arm I, laid out as experiment 666's.

Experiment 742's `e00742_export.py` (which describes the layout and the night rule in full): the
seed average (quantile by quantile, then sorted within the row), the night mask, the contract
grid, the layout, and the checks are imported from it. `--arm S` averages arm S's ten seeds into
`export/S/solar.parquet`, with arm S's daylight flags. `--arm I10` averages arm I's ten seeds
(experiment 742's stored seeds 0 to 2 and this experiment's seeds 3 to 9) into
`export/I10/solar.parquet`, with experiment 742's arm I daylight flags; that file is the benchmark
of every contrast, and experiment 742's three-seed arm I export is only the deliverable
reference. Every quantile is zero on half-hours where the sun is not above
the horizon at the middle of the half-hour. Any older file is deleted before the new one is built.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-*:ml-experiments/00743-* \
        <python> e00743_export.py --arm S [--seeds 0 1] [--partial]

`--partial` is for a smoke test: it keeps the series and origins that the fit files cover (which
may lie before the backtest year), and skips the checks that need the full year.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00666_export as old
import e00742_common as e742_paths  # ty: ignore[unresolved-import]
import e00742_export as e742  # ty: ignore[unresolved-import]
import e00743_common as paths
import polars as pl
from studies.pv_dataset import pv_sites


def fit_files(*, arm: str, seeds: list[int]) -> list[Path]:
    """Return the fit files of `seeds` of arm S or of arm I (I10); raise if a seed has none."""
    if arm == "S":
        files = [f for s in seeds for f in sorted(paths.FIT_DIR.glob(f"refit=*_seed={s}.parquet"))]
    else:
        files = paths.arm_i_fit_files(seeds=seeds)
    found = {int(p.stem.split("seed=")[1]) for p in files}
    if found != set(seeds):
        msg = f"arm {arm} has fit files of seeds {sorted(found)}, not {sorted(seeds)}"
        raise ValueError(msg)
    return files


def solar_frame(*, files: list[Path], inputs: Path, n_seeds: int, partial: bool) -> pl.DataFrame:
    """Return the seed-averaged solar file rows, zero wherever the sun is not above the horizon.

    Args:
        files: Every refit's fit file of every seed of the arm.
        inputs: The folder of the arm's input files, which hold the daylight flags.
        n_seeds: The number of seeds each refit must have.
        partial: Whether this is a smoke test (any number of refits, the covered grid only).

    Returns:
        The rows in experiment 666's layout.
    """
    keys = ["time_series_id", "init_time", "time"]
    refits = {p.stem.split("_seed=")[0] for p in files}
    mean = e742.average_seeds(
        files=files,
        keys=keys,
        n_refits=len(refits) if partial else 4,
        n_seeds=n_seeds,
    ).rename({"init_time": "nwp_init_time", "time": "valid_time"})
    flags = pl.concat(
        [
            pl.read_parquet(inputs / f"{s}.parquet").select(
                "time_series_id",
                nwp_init_time="init_time",
                valid_time="time",
                daylight="daylight",
            )
            for s in pv_sites()["site"].to_list()
            if (inputs / f"{s}.parquet").exists()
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
    parser.add_argument("--arm", choices=("S", "I10"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(paths.SEEDS))
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    if not args.partial and sorted(args.seeds) != list(paths.SEEDS):
        parser.error(f"the full export averages seeds {paths.SEEDS}")
    path = paths.EXPORT_PATH if args.arm == "S" else paths.I10_EXPORT_PATH
    path.unlink(missing_ok=True)
    frame = solar_frame(
        files=fit_files(arm=args.arm, seeds=args.seeds),
        inputs=paths.INPUTS_DIR if args.arm == "S" else e742_paths.inputs_dir(arm="I"),
        n_seeds=len(args.seeds),
        partial=args.partial,
    )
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
