# ruff: noqa: E402
"""Fit solar network PLP quarterly for arm SR20 of experiment 765 and forecast each origin.

The recipe is experiment 745's (`e00745_solar_fit.py`, copied here with the arms changed), which is
experiment 666's: the 18 inputs, the network, the 20 epochs, the 61-day stopping window, the
capacity rule, and the refits 2025-11-01, 2026-02-01, 2026-05-01, and 2026-08-01. The training loop
is experiment 742's `fit_network_with_history`.

- **SR20** trains on arm SR's inputs (`solar_inputs/SR`, SW-R shortwave) on the half-hours whose
  `daylight` flag (sun above the horizon at the midpoint) is True, seeds 100 to 119.
- **PM30, C30, IX30** are experiment 745's stored arms. They are refitted only as a smoke test,
  with `E00765_DATA_DIR` pointing at a scratch folder, so that no file of experiment 745 is touched
  (`fit_dir(write=True)` always writes to this experiment's folder).

A refit trains on rows whose half-hour is before the refit minus one day and whose run is before
the refit, which the script asserts, and forecasts the runs from the refit to three months later.
The quantile table and loss history go to `fits/<arm>/refit=<date>_seed=<seed>.parquet` and `.json`,
and the network state to `models/<arm>/solar_PLP_<arm>_<date>_seed<seed>.pt`, in experiment 765's
data folder. Each table has a stamp holding the SHA-256 of this script, the shared modules, the
arm's input files, and the options; a rerun skips a fit whose stamp matches and refuses to
overwrite one whose stamp differs or is missing. The peak GPU memory of the process is written to
each history, and the script stops above 12 GB. `--budget-seconds` stops before the next fit once
the fits have taken that long, and exits with code 8; any failure writes a record to `failures/`
and exits with code 3.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug> \
        OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 \
        -p OOMPolicy=continue taskset -c 8-11 .venv/bin/python \
        ml-experiments/00765-*/e00765_solar_fit.py --arm SR20 [--seeds 100] \
        [--refits 2025-09-01] [--init-from 2025-05-01 --init-to 2025-09-30] [--epochs 1] \
        [--sites A] [--budget-seconds 5400]
"""

import argparse
import json
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_network as network
import e00666_solar_fit as old
import e00742_solar_fit as e742  # ty: ignore[unresolved-import]
import e00765_common as paths
import e00765_fitting as fitting
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

paths.require_attributes(
    required={
        common: ("QUANTILES", "capacity_before"),
        network: ("DEVICE", "predict_quantiles"),
        old: (
            "COLUMNS",
            "EPOCHS",
            "MAX_LEAD_HOURS",
            "REFITS",
            "REFIT_GAP_DAYS",
            "REFIT_MONTHS",
            "VALIDATION_DAYS",
            "month_add",
        ),
        e742: ("fit_network_with_history",),
    }
)

SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00765_common.py",
    paths.CODE_DIR / "e00765_fitting.py",
    Path(old.__file__),
    Path(network.__file__),
    Path(e742.__file__),
)


def load_rows(
    *,
    inputs: Path,
    sites: list[str],
    daylight: str,
    init_from: datetime | None,
    init_to: datetime | None,
) -> pl.DataFrame:
    """Return the farms' rows flagged by `daylight` with lead below 348 h and all 18 inputs."""
    keep = pl.col(daylight) & (pl.col("lead_hours") < old.MAX_LEAD_HOURS)
    if init_from is not None:
        keep &= pl.col("init_time") >= init_from
    if init_to is not None:
        keep &= pl.col("init_time") <= init_to
    frame = pl.concat([pl.read_parquet(inputs / f"{s}.parquet") for s in sites]).filter(keep)
    missing = frame.select(pl.col(list(old.COLUMNS)).null_count()).row(0)
    if any(missing):
        msg = f"{daylight} rows with missing inputs: {missing}"
        raise ValueError(msg)
    return frame.sort("series", "init_time", "time")


def check_like_for_like(
    *, refit: datetime, train_rows: int, target_rows: int, last: object
) -> None:
    """Raise unless the rows match experiment 745's stored PM30 fit at the same refit.

    Arm SR20's training and target rows must be the rows of experiment 745's arm PM30, because the
    two arms differ only in six shortwave-derived input columns. The check reads PM30's seed-100
    history, when it exists.
    """
    path = paths.fit_dir(arm="PM30") / f"refit={refit:%Y-%m-%d}_seed=100.json"
    if not path.exists():
        msg = f"experiment 745's PM30 history {path} is missing: use one of its refit dates"
        raise FileNotFoundError(msg)
    stored = json.loads(path.read_text())
    ours = {"train_rows": train_rows, "target_rows": target_rows, "last_train_time": f"{last}"}
    differs = {k: (v, stored.get(k)) for k, v in ours.items() if stored.get(k) != v}
    if differs:
        msg = f"refit {refit:%Y-%m-%d}: rows differ from experiment 745's PM30 history: {differs}"
        raise AssertionError(msg)


def fit_and_predict(
    *,
    state_path: Path,
    train: pl.DataFrame,
    target: pl.DataFrame,
    refit: datetime,
    seed: int,
    epochs: int,
) -> tuple[np.ndarray, dict[str, object], Path]:
    """Train one network and return `target`'s quantiles, the history, and the state's temp file."""
    cutoff = refit - timedelta(days=old.REFIT_GAP_DAYS)
    is_stop = (train["time"] >= cutoff - timedelta(days=old.VALIDATION_DAYS)).to_numpy()
    is_fit = ~is_stop
    x = train.select(list(old.COLUMNS)).to_numpy().astype(np.float64)
    mean, std = x[is_fit].mean(axis=0), np.maximum(x[is_fit].std(axis=0), 1e-6)
    model, state, history = e742.fit_network_with_history(
        x=x,
        mu=train["pl_mean"].to_numpy().astype(np.float64),
        y=train["scaled"].to_numpy(),
        is_fit=is_fit,
        is_stop=is_stop,
        mean=mean,
        std=std,
        epochs=epochs,
        seed=seed,
    )
    state_tmp = fitting.save_state(
        path=state_path, payload={"state": state, "mean": mean.tolist(), "std": std.tolist()}
    )
    quantiles = network.predict_quantiles(
        model=model,
        x=target.select(list(old.COLUMNS)).to_numpy().astype(np.float64),
        mu=target["pl_mean"].to_numpy().astype(np.float64),
        mean=mean,
        std=std,
    )
    return quantiles, history, state_tmp


def parse_args() -> argparse.Namespace:
    """Return the command-line options; seeds default to the arm's own and must belong to it."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=tuple(paths.SOLAR_ARMS), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--budget-seconds", type=float, default=float("inf"))
    parser.add_argument(
        "--refits",
        type=str,
        nargs="+",
        default=[f"{r:%Y-%m-%d}" for r in old.REFITS],
        help="Refit dates (a smoke test passes one date before 2025-11-01).",
    )
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--init-to", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=old.EPOCHS)
    parser.add_argument("--sites", nargs="+", default=None, help="Farms (a smoke test passes one).")
    args = parser.parse_args()
    arm = paths.SOLAR_ARMS[args.arm]
    if args.seeds is None:
        args.seeds = list(arm.seeds)
    if not set(args.seeds) <= set(arm.seeds):
        parser.error(f"arm {args.arm}'s seeds are {arm.seeds[0]} to {arm.seeds[-1]}")
    return args


def main() -> None:  # noqa: PLR0915 - one linear driver
    """Fit every refit and seed of the arm, skipping fits whose stamp matches."""
    args = parse_args()
    arm = paths.SOLAR_ARMS[args.arm]

    def parse(text: str | None) -> datetime | None:
        return None if text is None else datetime.fromisoformat(text).replace(tzinfo=UTC)

    inputs = paths.solar_inputs_dir(inputs=arm.inputs)
    sites = pv_sites()
    if args.sites is not None:
        sites = sites.filter(pl.col("site").is_in(args.sites))
    names = sites["site"].to_list()
    for name in names:
        source = inputs / f"{name}.parquet"
        if arm.inputs != "IX" and not paths.stamp_path(source).exists():
            msg = f"{source} has no stamp; build it with e00765_solar_inputs.py"
            raise FileNotFoundError(msg)
    frame = load_rows(
        inputs=inputs,
        sites=names,
        daylight=arm.daylight,
        init_from=parse(args.init_from),
        init_to=parse(args.init_to),
    )
    options = (
        f"arm={args.arm} sites={sorted(names)} init_from={args.init_from} "
        f"init_to={args.init_to} epochs={args.epochs}"
    )
    stamp = paths.code_stamp(
        scripts=SCRIPTS,
        options=options + fitting.files_digest(files=[inputs / f"{n}.parquet" for n in names]),
    )
    print(
        f"arm {args.arm}: {frame.height:,} {arm.daylight} rows on device {network.DEVICE}; "
        f"stamp {stamp[:12]}",
        flush=True,
    )
    started = time.time()
    fit_seconds = 0.0
    for refit in sorted(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits):
        end = old.month_add(start=refit, months=old.REFIT_MONTHS)
        cutoff = refit - timedelta(days=old.REFIT_GAP_DAYS)
        cap = {
            row["site"]: common.capacity_before(
                time_series_id=row["time_series_id"],
                refit=refit,
                old_mw=row["effective_capacity_mw"],
            )
            for row in sites.iter_rows(named=True)
        }
        ratio = pl.col("series").replace_strict(
            {f: v["ratio"] for f, v in cap.items()}, return_dtype=pl.Float64
        )
        train = frame.filter(
            (pl.col("time") < cutoff) & (pl.col("init_time") < refit) & pl.col("actual").is_finite()
        ).with_columns(scaled=pl.col("actual").cast(pl.Float64) / ratio)
        target = frame.filter((pl.col("init_time") >= refit) & (pl.col("init_time") < end))
        if train.height == 0 or target.height == 0:
            msg = f"refit {refit:%Y-%m-%d}: {train.height} training rows, {target.height} target"
            raise ValueError(msg)
        last_train = train.select(pl.col("time").max()).item()
        if not last_train < cutoff:
            msg = (
                f"refit {refit:%Y-%m-%d}: a training half-hour {last_train} is not before {cutoff}"
            )
            raise AssertionError(msg)
        if (
            args.arm in {"SR20", "PM30"}
            and args.init_from is None
            and args.init_to is None
            and args.sites is None
        ):
            check_like_for_like(
                refit=refit, train_rows=train.height, target_rows=target.height, last=last_train
            )
        if train.select(pl.col("init_time").max()).item() >= refit:
            msg = f"refit {refit:%Y-%m-%d}: a training run is on or after the refit"
            raise AssertionError(msg)
        for seed in args.seeds:
            folder = paths.fit_dir(arm=args.arm, write=True)
            path = folder / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"
            if not paths.claim(path=path, stamp=stamp):
                continue
            if fit_seconds >= args.budget_seconds:
                print(
                    f"GPU budget: the fits took {fit_seconds:.0f} s, at or over the budget of "
                    f"{args.budget_seconds:.0f} s; stopping before refit {refit:%Y-%m-%d} seed "
                    f"{seed}",
                    flush=True,
                )
                sys.exit(paths.BUDGET_EXIT_CODE)
            fit_started = time.time()
            state_path = paths.model_dir(arm=args.arm, write=True) / (
                f"solar_PLP_{args.arm}_{refit:%Y-%m-%d}_seed{seed}.pt"
            )
            fraction, history, state_tmp = fit_and_predict(
                state_path=state_path,
                train=train,
                target=target,
                refit=refit,
                seed=seed,
                epochs=args.epochs,
            )
            history["seconds"] = time.time() - fit_started
            fit_seconds += history["seconds"]
            history["train_rows"] = train.height
            history["target_rows"] = target.height
            history["last_train_time"] = f"{last_train}"
            history["gpu_peak_gb"] = fitting.check_gpu_memory()
            history["stamp"] = stamp
            new_mw = target["series"].replace_strict(
                {f: v["new_mw"] for f, v in cap.items()}, return_dtype=pl.Float64
            )
            table = target.select("series", "time_series_id", "init_time", "time").with_columns(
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
                f"arm {args.arm} solar PLP refit {refit:%Y-%m-%d} seed {seed}: {table.height:,} "
                f"rows, {history['seconds']:.0f} s the fit, {time.time() - started:.0f} s in all, "
                f"best epoch {history['best_epoch']}, GPU peak {history['gpu_peak_gb']:.2f} GB, "
                f"host peak {fitting.peak_host_gb():.1f} GB",
                flush=True,
            )
    print(f"fits took {fit_seconds:.0f} s in all", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
