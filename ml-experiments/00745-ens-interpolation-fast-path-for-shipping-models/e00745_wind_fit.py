# ruff: noqa: E402
"""Fit wind network S monthly on one of experiment 745's wind arms and forecast each origin.

The recipe is experiment 666's (`e00666_wind_fit.py`, which describes it in full): the 10 weather
summaries, the lead terms, a one-hot farm, the mixture centred on the training mean, 40 epochs,
the 62-day stopping window, the capacity rule, experiment 210's idle mask, and the 12 monthly
refits from 2025-11-01 to 2026-10-01. The training loop is experiment 742's
`fit_network_with_history`, which repeats experiment 666's `fit_network` line for line and records
each epoch's losses. A refit trains on cases whose run stamp and valid time are both before the
refit, which the script asserts, and forecasts the 672 half-hours from 12:00 UTC of each run of the
following month.

- **WC20** reads `wind_features/WC` (production's linear interpolation of the wind components),
  seeds 100 to 119.
- **WS20** reads `wind_features/WS` (PCHIP through each member's components), seeds 100 to 119.

Every output goes to experiment 745's data folder: the quantile table and loss history to
`fits/<arm>/refit=<date>_seed=<seed>.parquet` and `.json`, and the network state to
`models/<arm>/wind_S_<arm>_<date>_seed<seed>.pt`; nothing is written to experiment 666's folder.
Stamps, the 12 GB GPU cap, the budget stop (exit 8), and the failure record (exit 3) work as in
`e00745_solar_fit.py`.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug> OMP_NUM_THREADS=1 \
        systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 taskset -c 0-7 \
        uv run --no-sync python ml-experiments/00745-*/e00745_wind_fit.py --arm WS20 \
        [--seeds 100] [--refits 2025-09-01] [--epochs 1] [--budget-seconds 5400]
"""

import argparse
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
import e00666_wind_fit as old
import e00742_solar_fit as e742  # ty: ignore[unresolved-import]
import e00745_common as paths
import e00745_fitting as fitting
import numpy as np
import polars as pl
from studies.power import scan_power
from studies.pv_dataset import wind_sites

paths.require_attributes(
    required={
        common: ("QUANTILES", "capacity_before", "RUN_TO_ORIGIN_HOURS", "RUN_TO_PUBLICATION_HOURS"),
        network: ("DEVICE", "predict_quantiles"),
        old: (
            "EPOCHS",
            "STOP_WINDOW_DAYS",
            "KEYS",
            "MASK_PATH",
            "WEATHER",
            "REFITS",
            "next_month",
            "design",
        ),
        e742: ("fit_network_with_history",),
    }
)

SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00745_common.py",
    paths.CODE_DIR / "e00745_fitting.py",
    Path(old.__file__),
    Path(network.__file__),
    Path(e742.__file__),
)


def load_cases(*, sites: pl.DataFrame, folder: Path) -> pl.DataFrame:
    """Return every case with its summaries, lead, and cleaned target, as experiment 666 builds."""
    features = pl.concat(
        [pl.read_parquet(folder / f"{s}.parquet") for s in sites["site"].to_list()]
    ).join(sites.select("time_series_id", "site", "effective_capacity_mw"), on="time_series_id")
    names = [*old.WEATHER, "pl_mean", "pl_sd"]
    missing = sum(features[n].null_count() + features[n].is_nan().sum() for n in names)
    if missing:
        msg = f"{missing} cases have no member summaries"
        raise ValueError(msg)
    power = (
        scan_power()
        .filter(pl.col("time_series_id").is_in(sites["time_series_id"].to_list()))
        .select("time_series_id", valid_time="time", power="power")
        .collect()
    )
    mask = pl.read_parquet(old.MASK_PATH).select("time_series_id", "valid_time")
    mask = mask.with_columns(masked=pl.lit(value=True))
    return (
        features.join(power, on=["time_series_id", "valid_time"], how="left", validate="m:1")
        .join(mask, on=["time_series_id", "valid_time"], how="left", validate="m:1")
        .with_columns(
            masked=pl.col("masked").fill_null(value=False),
            actual_norm=pl.col("power") / pl.col("effective_capacity_mw"),
            lead_hours=(pl.col("valid_time") - pl.col("power_fcst_init_time")).dt.total_minutes()
            / 60.0,
        )
        .with_columns(
            actual_clean=pl.when(pl.col("masked")).then(0.0).otherwise(pl.col("actual_norm"))
        )
        .sort("site", *old.KEYS)
    )


def fit_and_predict(
    *,
    state_path: Path,
    train: pl.DataFrame,
    target: pl.DataFrame,
    sites: list[str],
    refit: datetime,
    seed: int,
    epochs: int,
) -> tuple[np.ndarray, dict[str, object], Path]:
    """Train one network; return `target`'s quantile fractions, the history, and the state file."""
    cutoff = refit - timedelta(days=old.STOP_WINDOW_DAYS)
    is_fit = ((train["power_fcst_init_time"] < cutoff) & (train["valid_time"] < cutoff)).to_numpy()
    is_stop = ((train["power_fcst_init_time"] >= cutoff) & (train["valid_time"] < refit)).to_numpy()
    x = old.design(frame=train, sites=sites)
    mean, std = x[is_fit].mean(axis=0), np.maximum(x[is_fit].std(axis=0), 1e-6)
    y = train["target"].to_numpy()
    constant = float(y[is_fit].mean())
    model, state, history = e742.fit_network_with_history(
        x=x,
        mu=np.full(train.height, constant),
        y=y,
        is_fit=is_fit,
        is_stop=is_stop,
        mean=mean,
        std=std,
        epochs=epochs,
        seed=seed,
    )
    state_tmp = fitting.save_state(
        path=state_path,
        payload={"state": state, "mean": mean.tolist(), "std": std.tolist(), "constant": constant},
    )
    quantiles = network.predict_quantiles(
        model=model,
        x=old.design(frame=target, sites=sites),
        mu=np.full(target.height, constant),
        mean=mean,
        std=std,
    )
    return quantiles, history, state_tmp


def main() -> None:  # noqa: PLR0915 - one linear driver
    """Fit every refit and seed of the arm, skipping fits whose stamp matches."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=tuple(paths.WIND_ARMS), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(paths.WIND_SEEDS))
    parser.add_argument("--refits", nargs="+", default=[f"{r:%Y-%m-%d}" for r in old.REFITS])
    parser.add_argument("--epochs", type=int, default=old.EPOCHS)
    parser.add_argument("--budget-seconds", type=float, default=float("inf"))
    args = parser.parse_args()
    if not set(args.seeds) <= set(paths.WIND_SEEDS):
        parser.error(f"the wind arms' seeds are {paths.WIND_SEEDS[0]} to {paths.WIND_SEEDS[-1]}")
    folder = paths.wind_features_dir(inputs=paths.WIND_ARMS[args.arm])
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    for farm in sites:
        if not paths.stamp_path(folder / f"{farm}.parquet").exists():
            msg = f"{folder / farm}.parquet has no stamp; build it with e00745_wind_inputs.py"
            raise FileNotFoundError(msg)
    frame = load_cases(sites=sites_frame, folder=folder)
    stamp = paths.code_stamp(
        scripts=SCRIPTS,
        options=f"arm={args.arm} epochs={args.epochs}"
        + fitting.files_digest(files=[folder / f"{f}.parquet" for f in sites]),
    )
    print(f"arm {args.arm}: {frame.height:,} cases on {network.DEVICE}; stamp {stamp[:12]}")
    started = time.time()
    fit_seconds = 0.0
    for refit in sorted(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits):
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
        train = frame.filter(
            (pl.col("power_fcst_init_time") < refit)
            & (pl.col("valid_time") < refit)
            & pl.col("actual_clean").is_finite()
        ).with_columns(target=pl.col("actual_clean") / scale)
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
        for seed in args.seeds:
            path = paths.fit_dir(arm=args.arm) / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"
            if not paths.claim(path=path, stamp=stamp):
                continue
            if fit_seconds >= args.budget_seconds:
                print(
                    f"GPU budget: the fits took {fit_seconds:.0f} s; stopping before refit "
                    f"{refit:%Y-%m-%d} seed {seed}",
                    flush=True,
                )
                sys.exit(paths.BUDGET_EXIT_CODE)
            fit_started = time.time()
            state_path = paths.model_dir(arm=args.arm) / (
                f"wind_S_{args.arm}_{refit:%Y-%m-%d}_seed{seed}.pt"
            )
            fraction, history, state_tmp = fit_and_predict(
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
                f"arm {args.arm} wind S refit {refit:%Y-%m-%d} seed {seed}: {table.height:,} "
                f"rows, {history['seconds']:.0f} s the fit, {time.time() - started:.0f} s in all, "
                f"best epoch {history['best_epoch']}, GPU peak {history['gpu_peak_gb']:.2f} GB",
                flush=True,
            )
    print(f"fits took {fit_seconds:.0f} s in all", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
