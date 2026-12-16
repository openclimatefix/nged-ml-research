# ruff: noqa: E402
r"""Fit arm A and control C at the December refit 2026-12-01 and read out the December runs.

The training rows, the capacities, and the cut-off are experiment 812's release split (the
extended tables of experiment 808 up to the run of 2026-11-30, every training half-hour before
2026-11-30). The target rows are the runs of 2026-11-27 onward: the extended tables'
runs of 2026-11-27 to 2026-11-30 and experiment 812's December tables. Each fit writes the same
table as `e00813_fit.py` (`fits/arm=<arm>/refit=2026-12-01_seed=<seed>.parquet`), through the
unedited `run_fit` and `run_c` of `e00813_fit`. The scorer keeps the rows that experiment 812's
December check scores (runs of 2026-11-28 onward, valid times from 2026-12-01).

    PYTHONPATH=<folders of experiments 666, 742, 745, 791, 792, 795, 808, 812, and this one> \
        OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 \
        taskset -c 8-13 .venv/bin/python e00813_dec_fit.py [--arms A C] [--seeds 310 311]
"""

import argparse
import importlib
import os
import time
from datetime import UTC, datetime
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00795_common as p795
import e00812_a2_release as r812
import e00812_calibrator_release as release
import e00812_common as c812
import e00813_common as paths
import e00813_fit as fit
import polars as pl
from studies.pv_dataset import pv_sites

REFIT: Final[datetime] = datetime(2026, 12, 1, tzinfo=UTC)
FIRST_TARGET_RUN: Final[datetime] = datetime(2026, 11, 27, tzinfo=UTC)
SEEDS: Final[tuple[int, ...]] = tuple(range(310, 320))
"""Experiment 812's ten release seeds."""
TARGET_COLUMNS: Final[tuple[str, ...]] = (
    *fit.KEYS,
    "lead_hours",
    "actual",
    *fit.ENS_COLUMNS,
    *paths.SD_EXTRA,
)


def target_frame(*, names: list[str]) -> pl.DataFrame:
    """Return the daylight rows of the runs from 2026-11-27 with lead below 348 hours.

    Args:
        names: The farm identifiers.

    Returns:
        The extended tables' runs from `FIRST_TARGET_RUN` and the December tables' runs, with the
        11 ensemble inputs and the member standard deviations. `actual` is the live observed power
        over the stored capacity (experiment 788's `observed_power`), as experiment 812's scorer
        reads it, because the stored December tables stop at the day they were built.

    Raises:
        ValueError: If a key repeats or an ensemble input is missing.
    """
    keep = pl.col(fit.DAYLIGHT) & (pl.col("lead_hours") < fit.old.MAX_LEAD_HOURS)
    pieces = [
        pl.read_parquet(folder / f"{site}.parquet")
        .filter(keep & (pl.col("init_time") >= FIRST_TARGET_RUN))
        .select(TARGET_COLUMNS)
        for site in names
        for folder in (r812.ENS_EXTENDED_DIR, c812.DECEMBER_DIR)
    ]
    frame = pl.concat(pieces).sort("series", "init_time", "time")
    release.ensure_import_paths()  # puts experiment 788 and its imports on the path
    observed = importlib.import_module("e00788_decompose").observed_power()
    observed = observed.rename({"valid_time": "time"})
    frame = (
        frame.rename({"actual": "stored_actual"})
        .join(
            observed.with_columns(pl.col("time_series_id").cast(frame.schema["time_series_id"])),
            on=["time_series_id", "time"],
            how="left",
            validate="m:1",
        )
        .drop("stored_actual")
        .select(TARGET_COLUMNS)
    )
    if frame.select(pl.struct("series", "init_time", "time").is_duplicated().any()).item():
        msg = "a (series, init_time, time) key repeats across the December inputs"
        raise ValueError(msg)
    if any(frame.select(pl.col(list(fit.ENS_COLUMNS)).null_count()).row(0)):
        msg = "a December row lacks an ensemble input"
        raise ValueError(msg)
    return frame


def training_frame(*, names: list[str]) -> pl.DataFrame:
    """Return the extended tables' daylight rows with the analysis weather joined (all runs).

    This is `e00813_fit.load_rows` over experiment 808's extended tables and analysis weather,
    which experiment 812's release fit also reads.

    Args:
        names: The farm identifiers.

    Returns:
        One row per farm, run, and half-hour, with the 11 ensemble inputs, the member standard
        deviations, and the 11 analysis inputs.

    Raises:
        ValueError: If a row lacks an ensemble input.
    """
    keep = pl.col(fit.DAYLIGHT) & (pl.col("lead_hours") < fit.old.MAX_LEAD_HOURS)
    pieces = []
    for site in names:
        ens = (
            pl.read_parquet(r812.ENS_EXTENDED_DIR / f"{site}.parquet")
            .filter(keep)
            .select(*fit.KEYS, "lead_hours", "actual", *fit.ENS_COLUMNS, *paths.SD_EXTRA)
        )
        analysis = pl.read_parquet(r812.ANALYSIS_DIR / f"{site}.parquet").select(
            "time", **{f"{r812.SEED_COLUMN_PREFIX}{c}": pl.col(c) for c in fit.ENS_COLUMNS}
        )
        pieces.append(ens.join(analysis, on="time", how="left", validate="m:1"))
    frame = pl.concat(pieces)
    if any(frame.select(pl.col(list(fit.ENS_COLUMNS)).null_count()).row(0)):
        msg = "an extended-table row lacks an ensemble input"
        raise ValueError(msg)
    return frame.sort("series", "init_time", "time")


def main() -> None:
    """Fit the December refit of each requested arm and seed."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", choices=("A", "C"), default=["A", "C"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--epochs", type=int, default=p795.EPOCHS)
    args = parser.parse_args()
    sites = pv_sites()
    names = sites["site"].to_list()
    training = training_frame(names=names)
    train, cap, _ = r812.release_split(frame=training, sites=sites)
    r812.assert_training_window(train=train, refit=REFIT)
    target = target_frame(names=names)
    print(f"{train.height:,} training rows; {target.height:,} target rows", flush=True)
    for arm in args.arms:
        for seed in args.seeds:
            if fit.fit_path(arm=arm, refit=REFIT, seed=seed).exists():
                continue
            fit.check_stop_line()
            start = time.time()
            if arm == "C":
                fit.run_c(
                    refit=REFIT,
                    seed=seed,
                    frame=target,
                    train=train,
                    target=target,
                    cap=cap,
                    epochs=args.epochs,
                    job_start=start,
                )
            else:
                fit.run_fit(
                    arm="A",
                    refit=REFIT,
                    seed=seed,
                    train=train,
                    target=target,
                    cap=cap,
                    names=names,
                    epochs=args.epochs,
                    job_start=start,
                )


if __name__ == "__main__":
    paths.guarded_main(main)
