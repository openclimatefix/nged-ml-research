# ruff: noqa: E402
"""Refit wind network S under three treatments of the idle half-hours (experiment 784, Part B).

The recipe is experiment 745's arm WS20 (`e00745_wind_fit.py`, which describes it in full): the
`wind_features/WS` inputs, 40 epochs, the 62-day stopping window, the capacity rule, one pooled
network per monthly refit, and the 672 half-hours from 12:00 UTC of each run of the following
month. This script reuses `e00745_wind_fit.fit_and_predict` unedited and changes only which rows
train the network and what their target is.

- **R** trains on the raw reading of every half-hour.
- **Z** sets the target of every flagged half-hour to zero and keeps the row.
- **D** removes every flagged half-hour from the training rows and so from the stopping loss.
- **Z210** is Z with experiment 210's own mask file, as experiment 745 used. It exists only for
  the reproduction gate against experiment 745's stored WS20 fits.

For arms R, Z, and D, a refit's flags are rule R0 as of that refit (`e00784_masks.py --as-of`),
which stops 5 days before the refit. Every output goes to experiment 784's data folder (or to
`E00784_DATA_DIR`, for a smoke test), never to experiment 745's folder. The quantile table and
loss history go to `fits/<arm>/refit=<date>_seed=<seed>.parquet` and `.json`, and the network
state to `models/<arm>/`.

    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug>:ml-experiments/00745-<slug> \
        OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 \
        taskset -c 16-23 uv run --no-sync python ml-experiments/00784-*/e00784_wind_fit.py \
        --arm Z --seeds 100 --refits 2025-11-01 [--epochs 1] [--budget-seconds 5400]
"""

import argparse
import json
import os
import sys
import time
import traceback
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, Literal

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_network as network
import e00666_wind_fit as old
import e00745_common as paths  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00745_fitting as fitting  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00745_wind_fit as base  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import polars as pl
from studies.pv_dataset import wind_sites
from studies.sources import ML_EXPERIMENTS_DATA_DIR

type ArmType = Literal["R", "Z", "D", "Z210"]

SLUG: Final[str] = "00784-wind-idle-mask-monthly-refit-and-masked-training"
DATA_DIR: Final[Path] = (
    Path(os.environ["E00784_DATA_DIR"])
    if "E00784_DATA_DIR" in os.environ
    else ML_EXPERIMENTS_DATA_DIR / SLUG
)
MASK_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SLUG / "masks"
"""The as-of masks of `e00784_masks.py`; a smoke test's `E00784_DATA_DIR` leaves them in place."""
ARMS: Final[tuple[ArmType, ...]] = ("R", "Z", "D", "Z210")
SEEDS: Final[tuple[int, ...]] = tuple(range(100, 120))
FAILURE_EXIT_CODE: Final[int] = 3
"""Exit code of a failed script; the budget stop is 8, and the GPU launcher's refusal differs."""
BUDGET_EXIT_CODE: Final[int] = 8

paths.require_attributes(
    required={
        base: ("fit_and_predict", "load_cases", "SCRIPTS"),
        old: ("KEYS", "MASK_PATH", "REFITS", "EPOCHS", "next_month"),
        common: ("QUANTILES", "capacity_before", "RUN_TO_ORIGIN_HOURS", "RUN_TO_PUBLICATION_HOURS"),
        network: ("DEVICE",),
    }
)

SCRIPTS: Final[tuple[Path, ...]] = (Path(__file__), *base.SCRIPTS)


def mask_path(*, arm: ArmType, refit: datetime) -> Path:
    """Return the mask file that arm trains with at a refit."""
    if arm == "Z210":
        return Path(old.MASK_PATH)
    return MASK_DIR / f"as_of={refit:%Y-%m-%d}" / "mask.parquet"


def load_cases(*, sites: pl.DataFrame, folder: Path) -> pl.DataFrame:
    """Return every case with its summaries, lead, and raw normalised reading, with no mask.

    Args:
        sites: The wind farms (`wind_sites()`).
        folder: Experiment 745's `wind_features/WS` folder.

    Returns:
        One row per farm, run, and valid time, with `actual_norm` (the reading over capacity).
    """
    cases = base.load_cases(sites=sites, folder=folder)
    return cases.drop("masked", "actual_clean")


def train_rows(*, frame: pl.DataFrame, arm: ArmType, refit: datetime) -> pl.DataFrame:
    """Return the cases that train a refit, with `masked` and the arm's `actual_clean` column.

    Args:
        frame: The output of `load_cases`.
        arm: The treatment of flagged half-hours.
        refit: The refit time; every row's run stamp and valid time are before it.

    Returns:
        The training frame with `actual_clean` set per arm; arm D has no flagged rows.
    """
    mask = (
        pl.read_parquet(mask_path(arm=arm, refit=refit))
        .select("time_series_id", "valid_time")
        .with_columns(masked=pl.lit(value=True))
    )
    rows = (
        frame.filter(pl.col("power_fcst_init_time") < refit, pl.col("valid_time") < refit)
        .join(mask, on=["time_series_id", "valid_time"], how="left", validate="m:1")
        .with_columns(masked=pl.col("masked").fill_null(value=False))
    )
    if arm == "R":
        rows = rows.with_columns(actual_clean=pl.col("actual_norm"))
    elif arm == "D":
        rows = rows.filter(~pl.col("masked")).with_columns(actual_clean=pl.col("actual_norm"))
    else:
        rows = rows.with_columns(
            actual_clean=pl.when(pl.col("masked")).then(0.0).otherwise(pl.col("actual_norm"))
        )
    return rows.filter(pl.col("actual_clean").is_finite()).sort("site", *old.KEYS)


def guarded_main(main: Callable[[], None]) -> None:
    """Run `main`; on an exception write a failure record to this experiment's folder and exit 3."""
    try:
        main()
    except SystemExit:
        raise
    except BaseException as error:  # noqa: BLE001 - every failure gets a record
        folder = DATA_DIR / "failures"
        folder.mkdir(parents=True, exist_ok=True)
        now = datetime.now(tz=UTC)
        record = {
            "argv": sys.argv,
            "time": f"{now}",
            "exception": repr(error),
            "traceback": traceback.format_exc(),
        }
        path = folder / f"e00784_wind_fit_{now:%Y%m%dT%H%M%S}.json"
        path.write_text(json.dumps(record, indent=2))
        print(f"FAILED: {error!r}; record in {path}", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.exit(FAILURE_EXIT_CODE)


def main() -> None:  # noqa: PLR0915 - one linear driver
    """Fit every refit and seed of the arm, skipping fits whose stamp matches."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--refits", nargs="+", default=[f"{r:%Y-%m-%d}" for r in old.REFITS])
    parser.add_argument("--epochs", type=int, default=old.EPOCHS)
    parser.add_argument("--budget-seconds", type=float, default=float("inf"))
    args = parser.parse_args()
    if not set(args.seeds) <= set(SEEDS):
        parser.error(f"the seeds are {SEEDS[0]} to {SEEDS[-1]}")
    folder = paths.wind_features_dir(inputs="WS")
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    frame = load_cases(sites=sites_frame, folder=folder)
    refits = sorted(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits)
    mask_files = [mask_path(arm=args.arm, refit=r) for r in refits]
    stamp = paths.code_stamp(
        scripts=SCRIPTS,
        options=f"arm={args.arm} epochs={args.epochs}"
        + fitting.files_digest(files=[folder / f"{f}.parquet" for f in sites])
        + "".join(f"{p.parent.name}:{fitting.files_digest(files=[p])}" for p in mask_files),
    )
    print(f"arm {args.arm}: {frame.height:,} cases on {network.DEVICE}; stamp {stamp[:12]}")
    started = time.time()
    fit_seconds = 0.0
    for refit in refits:
        upper = old.next_month(day=refit)
        cap = {
            row["site"]: common.capacity_before(
                time_series_id=row["time_series_id"],
                refit=refit,
                old_mw=row["effective_capacity_mw"],
            )
            for row in sites_frame.iter_rows(named=True)
        }
        scale = pl.col("site").replace_strict(
            {f: cap[f]["ratio"] for f in sites}, return_dtype=pl.Float64
        )
        train = train_rows(frame=frame, arm=args.arm, refit=refit).with_columns(
            target=pl.col("actual_clean") / scale
        )
        last_train = train.select(pl.col("valid_time").max()).item()
        if not last_train < refit:
            msg = f"refit {refit:%Y-%m-%d}: a training case is valid at {last_train}"
            raise AssertionError(msg)
        first_valid = pl.col("power_fcst_init_time") + timedelta(
            hours=common.RUN_TO_ORIGIN_HOURS - common.RUN_TO_PUBLICATION_HOURS
        )
        target = frame.filter(
            (pl.col("power_fcst_init_time") >= refit)
            & (pl.col("power_fcst_init_time") < upper)
            & (pl.col("valid_time") >= first_valid)
            & (pl.col("valid_time") < first_valid + timedelta(days=14))
        )
        if train.height == 0 or target.height == 0:
            msg = f"refit {refit:%Y-%m-%d}: {train.height} training cases, {target.height} target"
            raise ValueError(msg)
        n_masked = int(train["masked"].sum())
        for seed in args.seeds:
            path = DATA_DIR / "fits" / args.arm / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"
            if not paths.claim(path=path, stamp=stamp):
                continue
            if fit_seconds >= args.budget_seconds:
                print(
                    f"GPU budget: the fits took {fit_seconds:.0f} s; stopping before refit "
                    f"{refit:%Y-%m-%d} seed {seed}",
                    flush=True,
                )
                sys.exit(BUDGET_EXIT_CODE)
            fit_started = time.time()
            state_path = (
                DATA_DIR
                / "models"
                / args.arm
                / (f"wind_S_{args.arm}_{refit:%Y-%m-%d}_seed{seed}.pt")
            )
            fraction, history, state_tmp = base.fit_and_predict(
                state_path=state_path,
                train=train,
                target=target,
                sites=sites,
                refit=refit,
                seed=seed,
                epochs=args.epochs,
            )
            history["seconds"] = time.time() - fit_started
            fit_seconds += history["seconds"]
            history["train_rows"] = train.height
            history["train_rows_flagged"] = n_masked
            history["target_rows"] = target.height
            history["last_train_time"] = f"{last_train}"
            history["gpu_peak_gb"] = fitting.check_gpu_memory()
            history["stamp"] = stamp
            new_mw = target["site"].replace_strict(
                {f: cap[f]["new_mw"] for f in sites}, return_dtype=pl.Float64
            )
            table = target.select(*old.KEYS).with_columns(
                refit=pl.lit(refit),
                seed=pl.lit(seed),
                new_mw=new_mw,
                **{
                    q: pl.Series(fraction[:, i] * new_mw.to_numpy())
                    for i, q in enumerate(common.QUANTILES)
                },
            )
            fitting.write_fit(
                path=path,
                table=table,
                history=history,
                stamp=stamp,
                state_tmp=state_tmp,
                state_path=state_path,
            )
            print(
                f"arm {args.arm} refit {refit:%Y-%m-%d} seed {seed}: {table.height:,} rows, "
                f"{history['seconds']:.0f} s the fit, {time.time() - started:.0f} s in all, "
                f"best epoch {history['best_epoch']}, GPU peak {history['gpu_peak_gb']:.2f} GB, "
                f"{n_masked:,} flagged training rows",
                flush=True,
            )
    print(f"fits took {fit_seconds:.0f} s in all", flush=True)


if __name__ == "__main__":
    guarded_main(main)
